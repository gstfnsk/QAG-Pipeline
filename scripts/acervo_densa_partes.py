#!/usr/bin/env python3
"""Dense retrieval over the collection with fields split into parts of at most N tokens.

Complements acervo_retrieval.py --densa (decided by the author on 03/12/2026).
There, a field is split only when it does not fit the 2,048 tokens of the
model, and one vector per long field tended to represent the topic of the
field more than its specific facts. Here the part size is smaller, so the
effect of the unit size can be measured. Two sizes were run: 512 tokens (the
limit used in earlier work on the same collection, Dias, 2026) and 128 tokens
(close to the 100-word blocks of DPR, Karpukhin et al., 2020, and to the size
of the selected passages). The 128-token parts are the main configuration.

Everything else is the same as in acervo_retrieval.py: the index has the same
fields (chunks_est, titles and keywords included, no metadata), the same rule
for the right field (any field that contains the passage; strict: only fields
of the question's own project) and the same project rule (best score among its
fields). The same prompts are used, and the question vectors are read from the
same --vetores folder (same model, prompts and num_ctx), so the questions are
not embedded again.

Rule for the parts (--tamanho-parte N, counted with the prompt prefix and the
special tokens, as the 2,048 of acervo_retrieval.py):
- a field that fits in N tokens keeps one vector, whole;
- a longer field is split by whole sentences (the sentence splitter of the
  passage selection), grouped while the sum of their token counts fits, with
  one sentence repeated at the boundary; a sentence that does not fit alone is
  split by words. This is the rule of acervo_retrieval.py with N in place of
  2,048;
- the tokens are counted locally, with the model's SentencePiece tokenizer
  (--tokenizador). Each part is counted again as a whole and split in half if
  it passes N, so no part is longer than N by the local count. Ollama is called
  with num_ctx 2,048, so a part is never cut;
- the score of a split field is the best score of its parts.
The parts of many fields are sent to Ollama together (--lote parts per call),
instead of one call per part.

The field vectors go to the --vetores folder under a name with N
(campos_acervo_partes{N}), so runs with different sizes do not mix and each one
resumes where it stopped. The metadata file keeps the character spans of every
part; acervo_bm25_partes.py reads them to index BM25 over the same parts.
--limite-campos M embeds only up to M fields and stops, to measure the speed
before the full run.

Optional comparison, by question: --comparar-densa (the --por-pergunta file of
acervo_retrieval.py --densa) and --comparar-bm25 (the same for BM25). With
them, the report also has Hit@1 and Hit@10 by quartile of the size of the
right field, and how many questions kept, lost or gained the hit at 10 against
the 2,048-token run. The size of the right field is the size of the first
field of the question's own project that contains the passage, the same for
every system.

stdout gets only aggregated numbers, the versions and the SHA-256 of the input
files. --por-pergunta (optional) writes, for each question, the project code,
its position, a short SHA-256 of the question text and the ranks, with no text.
Input files are only read.

Usage:
    # speed test (embeds the first N fields and stops; the vectors are kept)
    python acervo_densa_partes.py corpus.json qa_dataset.json --tamanho-parte 128 \
        --vetores vectors_embeddinggemma --tokenizador embeddinggemma/tokenizer.model --limite-campos 2000
    # full run (continues from the saved vectors)
    python acervo_densa_partes.py corpus.json qa_dataset.json --tamanho-parte 128 \
        --vetores vectors_embeddinggemma --tokenizador embeddinggemma/tokenizer.model \
        --comparar-densa acervo_dense_per_question.jsonl --comparar-bm25 acervo_bm25_per_question.jsonl \
        --por-pergunta acervo_dense_parts128_per_question.jsonl > acervo_dense_parts128_results.txt
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from acervo_retrieval import (DOCUMENT_PROMPT, NUM_CTX, QUERY_PROMPTS, TOKENIZER_CHECK, BM25Index, Fields,
                              LocalCountEmbedder, SourceFinder, TooLong, VectorStore, dense_rank_of, fill,
                              load_per_question, log, make_tokenizer, question_hash, report, sha256,
                              texts_hash)
from select_passages import (OllamaTimeout, OllamaUnavailable, ensure_local_url, http_json, installed_models,
                             sentence_spans)

FIELDS_PER_SAVE = 256  # fields embedded between two saves (the run resumes from the last save)
QUERY_BLOCK = 64
MIN_PART = 32


def split_rule(part_tokens: int) -> str:
    return (f"partes de até {part_tokens} tokens com o prefixo (contagem local, SentencePiece): campo que cabe fica "
            "inteiro; senão, frases inteiras agrupadas enquanto a soma das contagens cabe, 1 frase repetida na "
            "fronteira, frase longa dividida por palavras, parte recontada inteira e dividida ao meio se passar; "
            "nota do campo = maior nota das partes")


class PartEmbedder(LocalCountEmbedder):
    """LocalCountEmbedder with a part size of N tokens (prefix included) instead of the context of the model."""

    def __init__(self, base_url: str, model: str, timeout: int, tokenizer_path: Path, part_tokens: int) -> None:
        super().__init__(base_url, model, timeout, tokenizer_path)
        self.part_tokens = part_tokens

    def budget(self) -> int:
        if self.overhead is None:
            self.tokens("")  # sets the overhead (prefix with the special tokens, counted by Ollama)
        return self.part_tokens - self.overhead

    def fits(self, text: str) -> bool:
        return self.tokens(text) <= self.part_tokens

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Character spans of the parts of a field that does not fit (same grouping as Embedder.split)."""
        budget = self.budget()
        units: list[tuple[int, int, int]] = []
        for sentence in sentence_spans(text):
            units += self.fit_units(text, sentence["start_char"], sentence["end_char"], budget)
        chunks, i = [], 0
        while i < len(units):
            j, total = i, 0
            while j < len(units) and total + units[j][2] <= budget:
                total += units[j][2]
                j += 1
            chunks.append(units[i:j])
            if j == len(units):
                break
            overlap = j - 1 > i and units[j - 1][2] + units[j][2] <= budget
            i = j - 1 if overlap else j
        spans = []
        for chunk in chunks:
            spans += self.checked(text, chunk)
        covered = np.zeros(len(text), dtype=bool)
        for start, end in spans:
            covered[start:end] = True
        missing = [i for i, c in enumerate(text) if not c.isspace() and not covered[i]]
        if missing:
            sys.exit(f"Erro na divisão: {len(missing)} caracteres do campo ficaram fora das partes.")
        return spans

    def checked(self, text: str, chunk: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
        """The chunk as one part if its whole text fits (the sum of the sentence counts is an estimate);
        otherwise its halves. A chunk of one unit always fits, because the unit was counted alone."""
        start, end = chunk[0][0], chunk[-1][1]
        if len(chunk) == 1 or self.fits(text[start:end]):
            return [(start, end)]
        middle = len(chunk) // 2
        return self.checked(text, chunk[:middle]) + self.checked(text, chunk[middle:])


def embed_parts(embedder: PartEmbedder, texts: list[str], batch: int) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch):
        piece = texts[start:start + batch]
        try:
            vectors.append(embedder.vectors([DOCUMENT_PROMPT + t for t in piece]))
        except TooLong:
            sys.exit(f"O Ollama recusou uma parte de até {embedder.part_tokens} tokens (num_ctx {NUM_CTX}): "
                     "confira o tokenizador.")
    return np.vstack(vectors)


def fill_parts(store: VectorStore, texts: list[str], embedder: PartEmbedder, args, stop_at: int | None) -> None:
    total = len(texts)
    end = total if stop_at is None else min(stop_at, total)
    if store.done >= end:
        return
    start_count, started, parts_now = store.done, time.monotonic(), 0
    position = store.done
    while position < end:
        batch = texts[position:min(position + FIELDS_PER_SAVE, end)]
        plan, inputs = [], []
        for text in batch:
            if embedder.fits(text):
                plan.append(None)
                inputs.append(text)
            else:
                spans = embedder.spans(text)
                plan.append(spans)
                inputs += [text[s:e] for s, e in spans]
        vectors = embed_parts(embedder, inputs, args.lote)
        rows, splits, k = [], {}, 0
        for i, spans in enumerate(plan):
            if spans is None:
                rows.append(vectors[k])
                k += 1
            else:
                splits[i] = (spans, vectors[k:k + len(spans)])
                rows.append(np.zeros(vectors.shape[1], dtype=np.float32))
                k += len(spans)
        store.write(position, np.vstack(rows), splits, total)
        position += len(batch)
        parts_now += len(inputs)
        elapsed = time.monotonic() - started
        rate = (position - start_count) / elapsed
        log(f"  campos: {position:,} de {total:,} | {rate:.1f} campos/s | {parts_now / elapsed:.1f} vetores/s | "
            f"~{(total - position) / rate / 3600:.1f} h para terminar tudo")


def hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def cell(ranks: list, members: list[int]) -> str:
    n = len(members)
    return f"{sum(hit(ranks[i], 1) for i in members) / n:6.1%} / {sum(hit(ranks[i], 10) for i in members) / n:6.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="Corpus completo anterior à seleção (chunks_est e metadados).")
    parser.add_argument("dataset_json", type=Path, help="Dataset oficial: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--tamanho-parte", type=int, required=True,
                        help=f"Tamanho máximo de cada parte, em tokens, com o prefixo ({MIN_PART} a {NUM_CTX}).")
    parser.add_argument("--vetores", type=Path, required=True, help="Pasta dos vetores (a mesma do acervo_retrieval.py).")
    parser.add_argument("--tokenizador", type=Path, required=True,
                        help="tokenizer.model do embeddinggemma (SentencePiece), para contar os tokens localmente.")
    parser.add_argument("--modelo", default="embeddinggemma")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--lote", type=int, default=32, help="Partes por chamada ao Ollama (padrão 32).")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--limite-campos", type=int, help="Só gera os vetores até N campos e para (teste de tempo).")
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    parser.add_argument("--por-pergunta", type=Path, help="Arquivo JSONL com as posições de cada pergunta (sem texto).")
    parser.add_argument("--comparar-densa", type=Path, help="Saída --por-pergunta do acervo_retrieval.py --densa.")
    parser.add_argument("--comparar-bm25", type=Path, help="Saída --por-pergunta do acervo_retrieval.py (BM25).")
    args = parser.parse_args()
    if not MIN_PART <= args.tamanho_parte <= NUM_CTX:
        parser.error(f"--tamanho-parte precisa estar entre {MIN_PART} e {NUM_CTX}.")
    for name in ("lote", "timeout", "limite_campos", "limite"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} precisa ser positivo.")
    if not args.tokenizador.is_file():
        parser.error(f"Tokenizador não encontrado: {args.tokenizador}")
    part = args.tamanho_parte

    args.ollama_url = ensure_local_url(args.ollama_url)  # check Ollama before the slow steps
    try:
        models = {m["name"]: m.get("digest", "?") for m in
                  http_json(f"{args.ollama_url}/api/tags", timeout=30).get("models", [])}
        ollama_version = http_json(f"{args.ollama_url}/api/version", timeout=30).get("version", "?")
    except (OllamaUnavailable, OllamaTimeout) as error:
        sys.exit(f"Ollama não respondeu: {error}")
    model_name = args.modelo if args.modelo in models else f"{args.modelo}:latest"
    if model_name not in models:
        sys.exit(f"Modelo {args.modelo} não está instalado. Rode: ollama pull {args.modelo}\n"
                 f"Instalados: {', '.join(installed_models(args.ollama_url, 30))}")
    digest = models[model_name]
    embedder = PartEmbedder(args.ollama_url, model_name, args.timeout, args.tokenizador, part)
    tokenizer_sha = sha256(args.tokenizador)
    tokenizer_check = embedder.check()
    log("Conferência do tokenizador (Ollama × local): " + ", ".join(f"{a} × {b}" for a, b in tokenizer_check))
    if embedder.budget() <= 0:
        sys.exit(f"--tamanho-parte {part} não cabe nem o prefixo ({embedder.overhead} tokens).")

    log("Carregando os campos do acervo...")
    fields = Fields(args.corpus_json)
    log(f"Campos: {len(fields.texts):,} em {len(fields.project_codes):,} projetos. Montando o índice BM25 "
        "(só para achar os campos de cada passagem)...")
    tokenize = make_tokenizer()
    index = BM25Index([tokenize(text) for text in fields.texts], 1.2, 0.75)
    finder = SourceFinder(fields, index, tokenize)

    with args.dataset_json.open(encoding="utf-8") as file:
        dataset: dict[str, list[dict]] = json.load(file)
    queries = [(project, position, q) for project, questions in dataset.items() for position, q in enumerate(questions)]
    if args.limite:
        queries = queries[: args.limite]
    if not queries:
        sys.exit("Nenhuma pergunta.")

    log("Achando os campos que contêm a passagem de cada pergunta...")
    relevant_lists, own_lists, has_other_copies = [], [], []
    why = Counter()
    for project, _, question in queries:
        matches, notes = finder.find(question["passagem"], project)
        own = [d for d in matches if fields.owner[d] == project]
        relevant_lists.append(matches)
        own_lists.append(own)
        has_other_copies.append(any(fields.owner[d] != project for d in matches))
        why.update(notes)
        if not matches:
            why["passagem_em_nenhum_campo"] += 1
        elif not own:
            why["passagem_so_em_outros_projetos"] += 1

    distinct: list[str] = []
    distinct_index: dict[str, int] = {}
    field_distinct = []
    for text in fields.texts:
        if text not in distinct_index:
            distinct_index[text] = len(distinct)
            distinct.append(text)
        field_distinct.append(distinct_index[text])
    field_distinct_array = np.asarray(field_distinct, dtype=np.int64)

    args.vetores.mkdir(parents=True, exist_ok=True)
    rule = f"{split_rule(part)} | tokenizer.model SHA-256 {tokenizer_sha[:16]}"
    identity = {"modelo": model_name, "digest": digest, "prompt": DOCUMENT_PROMPT, "num_ctx": NUM_CTX,
                "tamanho_parte": part, "divisao": rule, "textos": len(distinct), "sha256_textos": texts_hash(distinct)}
    store = VectorStore(args.vetores, f"campos_acervo_partes{part}", identity)
    log(f"Vetores dos campos (partes de {part} tokens): {store.done:,} de {len(distinct):,} já feitos.")
    fill_parts(store, distinct, embedder, args, args.limite_campos)
    if args.limite_campos:
        print(f"Teste de tempo: {store.done:,} de {len(distinct):,} campos com vetor "
              f"({len(store.meta['divididas']):,} divididos em {store.meta['subtrechos']:,} partes; "
              f"a estimativa de tempo está no terminal). Rode de novo sem --limite-campos para continuar.")
        return

    question_texts = [q["pergunta"] for _, _, q in queries]
    questions_sha = texts_hash(question_texts)
    query_vectors, reused = {}, {}
    for variant, prompt in QUERY_PROMPTS.items():
        qstore = VectorStore(args.vetores, f"perguntas_{variant}_{questions_sha[:8]}",
                             {"modelo": model_name, "digest": digest, "prompt": prompt, "num_ctx": NUM_CTX,
                              "textos": len(question_texts), "sha256_textos": questions_sha})
        reused[variant] = qstore.done == len(question_texts)
        fill(qstore, question_texts, prompt, embedder, args, f"perguntas ({variant})", False)
        query_vectors[variant] = np.array(qstore.vectors, dtype=np.float32)

    log("Calculando as posições...")
    names = {"campo": "campo", "estrita": "campo_mesmo_projeto", "projeto": "projeto"}
    ranks = {v: {key: [] for key in names} for v in QUERY_PROMPTS}
    field_vectors = np.array(store.vectors, dtype=np.float32)
    divided = {int(i): tuple(v) for i, v in store.meta["divididas"].items()}
    divided_rows = np.asarray(sorted(divided, key=lambda i: divided[i][0]), dtype=np.int64)
    sub_starts = np.asarray([divided[i][0] for i in divided_rows], dtype=np.int64)
    sub_vectors = store.sub_vectors()
    for variant in QUERY_PROMPTS:
        vectors = query_vectors[variant]
        for start in range(0, len(queries), QUERY_BLOCK):
            batch = vectors[start:start + QUERY_BLOCK]
            block = batch @ field_vectors.T  # cosine: vectors are normalized
            if sub_vectors is not None:  # a split field scores the best of its parts
                block[:, divided_rows] = np.maximum.reduceat(batch @ sub_vectors.T, sub_starts, axis=1)
            for offset, distinct_scores in enumerate(block):
                i = start + offset
                scores = distinct_scores[field_distinct_array]
                ranks[variant]["campo"].append(dense_rank_of(scores, relevant_lists[i]))
                ranks[variant]["estrita"].append(dense_rank_of(scores, own_lists[i]))
                position = fields.project_position.get(queries[i][0])
                ranks[variant]["projeto"].append(
                    None if position is None else dense_rank_of(fields.project_scores(scores), [position]))
            if (start // QUERY_BLOCK) % 50 == 0:
                log(f"  {variant}: {min(start + QUERY_BLOCK, len(queries)):,} de {len(queries):,} perguntas")
    split_source = sum(any(field_distinct[d] in divided for d in own) for own in own_lists)

    if args.por_pergunta:
        with args.por_pergunta.open("w", encoding="utf-8") as output:
            for i, (project, position, question) in enumerate(queries):
                record = {"projeto": project, "indice": position, "hash_pergunta": question_hash(question["pergunta"]),
                          "copias_em_outros_projetos": has_other_copies[i], "tamanho_parte": part}
                for variant in QUERY_PROMPTS:
                    for key, name in names.items():
                        record[f"rank_{name}_{variant}"] = ranks[variant][key][i]
                output.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ stdout: only numbers
    print(f"=== Busca densa no acervo original com partes de até {part} tokens: campo e projeto de cada pergunta ===")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | Ollama {ollama_version}")
    for path in (args.corpus_json, args.dataset_json):
        print(f"SHA-256 {path.name}: {sha256(path)}")
    print(f"modelo: {model_name} | digest {digest} | dimensão {store.meta['dimensao']} | num_ctx {NUM_CTX} | "
          f"similaridade do cosseno, busca exata")
    print(f"campo: \"{DOCUMENT_PROMPT}<parte>\"")
    for variant, prompt in QUERY_PROMPTS.items():
        print(f"pergunta ({variant}): \"{prompt}<pergunta>\" | vetores "
              f"{'reaproveitados' if reused[variant] else 'gerados'}")
    print(f"\níndice: {len(fields.texts):,} campos em {len(fields.project_codes):,} projetos | "
          f"textos distintos: {len(distinct):,}")
    counts = [n for _, n in divided.values()]
    whole = len(distinct) - len(divided)
    print(f"  campos inteiros (cabem em {part} tokens): {whole:,} ({whole / len(distinct):.1%}) | divididos: "
          f"{len(divided):,} ({len(divided) / len(distinct):.1%}), em {store.meta['subtrechos']:,} partes"
          + (f" (mediana {statistics.median(counts):,.0f}, máximo {max(counts):,} por campo)" if counts else ""))
    print(f"  vetores no índice: {whole + store.meta['subtrechos']:,}")
    print(f"  divisão: {rule}")
    print(f"  conferência do tokenizador em {len(TOKENIZER_CHECK)} frases fixas (Ollama × local, com o prefixo): "
          + ", ".join(f"{a} × {b}" for a, b in tokenizer_check))
    print(f"\nperguntas: {len(queries):,} (todas ficam no denominador)")
    print(f"  passagem em nenhum campo do acervo: {why['passagem_em_nenhum_campo']:,}")
    print(f"  passagem só em campos de outros projetos: {why['passagem_so_em_outros_projetos']:,}")
    print(f"  passagem com cópias em campos de outros projetos: {sum(has_other_copies):,}")
    print(f"  campo certo (do próprio projeto) dividido em partes: {split_source:,}")

    missing = "fonte ausente do índice"
    without = [i for i, other in enumerate(has_other_copies) if not other]
    for variant in QUERY_PROMPTS:
        print(f"\n=== Pergunta com \"{QUERY_PROMPTS[variant].strip()}\" ===")
        report("Projeto certo (nota do projeto = melhor nota entre os seus campos)", ranks[variant]["projeto"], missing)
        report("Campo certo, qualquer campo que contém a passagem conta", ranks[variant]["campo"], missing)
        report("Campo certo, só campos do próprio projeto contam", ranks[variant]["estrita"], missing)
        report("Campo certo, sem as perguntas cuja passagem tem cópias em outros projetos",
               [ranks[variant]["campo"][i] for i in without], missing)

    # ------------------------------------------------------------ comparison with the earlier runs
    others = {}
    for label, path, key in (("BM25", args.comparar_bm25, "rank_campo"),
                             ("densa 2048", args.comparar_densa, "rank_campo_busca")):
        if path is None:
            continue
        old = load_per_question(path, queries)
        if old is None:
            continue
        if key not in old[0]:
            print(f"\n{path.name} não tem {key}: confira se é a saída do sistema certo.")
            continue
        others[label] = [r[key] for r in old]
    if not others:
        return
    mine = ranks["busca"]["campo"]
    systems = {**others, f"densa {part}": mine}
    print("\n=== Comparação por pergunta (campo certo, qualquer cópia; densa com \"search result\") ===")
    members = [i for i in range(len(queries)) if own_lists[i]]
    length = {i: len(fields.texts[min(own_lists[i])]) for i in members}
    print("Hit@1 / Hit@10 por quartil do tamanho do campo certo (caracteres; primeiro campo do próprio projeto "
          "que contém a passagem):")
    print("  " + " | ".join(["grupo", "perguntas"] + list(systems)))
    print("  " + " | ".join(["todas", f"{len(queries):,}"] + [cell(r, list(range(len(queries))))
                                                              for r in systems.values()]))
    if members:
        edges = np.percentile([length[i] for i in members], [25, 50, 75])
        quartile = {i: int(np.searchsorted(edges, length[i], side="left")) for i in members}
        for q in range(4):
            group = [i for i in members if quartile[i] == q]
            label = f"Q{q + 1} (≤ {edges[q]:,.0f})" if q < 3 else f"Q4 (> {edges[2]:,.0f})"
            if group:
                print("  " + " | ".join([label, f"{len(group):,}"] + [cell(r, group) for r in systems.values()]))
    if "densa 2048" in others:
        old = others["densa 2048"]
        kept = sum(hit(a, 10) and hit(b, 10) for a, b in zip(old, mine))
        lost = sum(hit(a, 10) and not hit(b, 10) for a, b in zip(old, mine))
        gained = sum(not hit(a, 10) and hit(b, 10) for a, b in zip(old, mine))
        print(f"\nHit@10, densa 2048 × densa {part}: manteve o acerto {kept:,} | perdeu {lost:,} | ganhou {gained:,} | "
              f"errou nas duas {len(mine) - kept - lost - gained:,}")


if __name__ == "__main__":
    main()
