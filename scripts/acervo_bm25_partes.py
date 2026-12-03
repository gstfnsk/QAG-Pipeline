#!/usr/bin/env python3
"""BM25 over the collection with the same parts as acervo_densa_partes.py.

Complements acervo_densa_partes.py (decided by the author on 03/12/2026). With
parts of 128 tokens, the dense retrieval reached BM25, but BM25 still indexed
whole fields. This script indexes BM25 over the same parts, so both systems
use the same unit.

The parts are not computed again: their character spans are read from the
metadata of the dense run (campos_acervo_partes{N}.json in --vetores), so they
are exactly the same. The metadata must come from a complete run over the same
fields (same number of distinct texts and the same SHA-256 of their texts).
Ollama is not used.

Index: every field of acervo_retrieval.py (copies included, as in its BM25
run). A field that the dense run kept whole is one document; a split field
gives one document per part (the boundary sentence repeated in two parts, as
in the dense run). Same text preparation, k1, b and tie rule as
acervo_retrieval.py; the idf and the average length are those of the parts.
Score of a field: the best score of its parts. Score of a project: the best
score of its fields. A field (or project) with score 0 is not retrieved.

Right answer: the same as acervo_retrieval.py (a field that contains the
passage; strict: only fields of the question's own project; project: the
question's own project). The fields that contain each passage are found in a
second BM25 index of whole fields, as in acervo_retrieval.py.

Optional comparison, by question: --comparar-bm25 (acervo_retrieval.py, whole
fields), --comparar-densa (acervo_retrieval.py --densa, 2,048) and
--comparar-densa-partes (acervo_densa_partes.py with the same N). With them,
the report has Hit@1 and Hit@10 by quartile of the size of the right field for
every system given, with the same quartiles as acervo_densa_partes.py, and how
many questions each pair of systems gets right in the top 10.

stdout gets only aggregated numbers, the versions and the SHA-256 of the input
files. --por-pergunta (optional) writes, for each question, the project code,
its position, a short SHA-256 of the question text and the ranks, with no text.
Input files are only read.

Usage:
    python acervo_bm25_partes.py corpus.json qa_dataset.json --tamanho-parte 128 \
        --vetores vectors_embeddinggemma \
        --comparar-bm25 acervo_bm25_per_question.jsonl --comparar-densa acervo_dense_per_question.jsonl \
        --comparar-densa-partes acervo_dense_parts128_per_question.jsonl \
        --por-pergunta acervo_bm25_parts128_per_question.jsonl > acervo_bm25_parts128_results.txt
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

from acervo_retrieval import (BM25Index, Fields, SourceFinder, bm25_rank_of, load_per_question, log,
                              make_tokenizer, question_hash, report, sha256, texts_hash)


class Lazy:
    """A sized sequence that tokenizes its documents only while BM25Index reads them (saves memory)."""

    def __init__(self, n: int, make) -> None:
        self.n, self.make = n, make

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        for i in range(self.n):
            yield self.make(i)


def hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def cell(ranks: list, members: list[int]) -> str:
    n = len(members)
    return f"{sum(hit(ranks[i], 1) for i in members) / n:6.1%} / {sum(hit(ranks[i], 10) for i in members) / n:6.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="Corpus completo anterior à seleção (chunks_est e metadados).")
    parser.add_argument("dataset_json", type=Path, help="Dataset oficial: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--tamanho-parte", type=int, required=True, help="Tamanho das partes da rodada densa (tokens).")
    parser.add_argument("--vetores", type=Path, required=True,
                        help="Pasta dos vetores da rodada densa (só os metadados das partes são lidos).")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    parser.add_argument("--por-pergunta", type=Path, help="Arquivo JSONL com as posições de cada pergunta (sem texto).")
    parser.add_argument("--comparar-bm25", type=Path, help="Saída --por-pergunta do acervo_retrieval.py (BM25).")
    parser.add_argument("--comparar-densa", type=Path, help="Saída --por-pergunta do acervo_retrieval.py --densa.")
    parser.add_argument("--comparar-densa-partes", type=Path,
                        help="Saída --por-pergunta do acervo_densa_partes.py com o mesmo tamanho de parte.")
    args = parser.parse_args()
    if args.k1 <= 0:
        parser.error("--k1 precisa ser maior que 0.")
    if not 0 <= args.b <= 1:
        parser.error("--b precisa estar entre 0 e 1.")
    if args.limite is not None and args.limite <= 0:
        parser.error("--limite precisa ser positivo.")
    part = args.tamanho_parte
    meta_path = args.vetores / f"campos_acervo_partes{part}.json"
    if not meta_path.is_file():
        sys.exit(f"Metadados das partes não encontrados: {meta_path}. Rode antes o acervo_densa_partes.py com "
                 f"--tamanho-parte {part}.")

    import spacy
    versions = f"Python {platform.python_version()} | NumPy {np.__version__} | spaCy {spacy.__version__}"

    log("Carregando os campos do acervo...")
    fields = Fields(args.corpus_json)
    distinct: list[str] = []
    distinct_index: dict[str, int] = {}
    field_distinct = []
    for text in fields.texts:
        if text not in distinct_index:
            distinct_index[text] = len(distinct)
            distinct.append(text)
        field_distinct.append(distinct_index[text])

    with meta_path.open(encoding="utf-8") as file:
        meta = json.load(file)
    problems = []
    if meta.get("tamanho_parte") != part:
        problems.append(f"tamanho_parte {meta.get('tamanho_parte')}")
    if meta.get("textos") != len(distinct) or meta.get("sha256_textos") != texts_hash(distinct):
        problems.append("os textos dos campos são outros")
    if meta.get("feitos") != len(distinct):
        problems.append(f"rodada incompleta ({meta.get('feitos'):,} de {len(distinct):,} campos)")
    if problems:
        sys.exit(f"{meta_path.name} não serve para este corpus: {'; '.join(problems)}.")
    spans = {int(i): [tuple(s) for s in v] for i, v in meta["intervalos"].items()}
    for i, field_spans in spans.items():
        text = distinct[i]
        if not field_spans or any(not 0 <= s < e <= len(text) for s, e in field_spans):
            sys.exit(f"Intervalo inválido nas partes do texto {i}.")

    # Documents: (field, start, end), in field order; a field kept whole has one document with its whole text.
    documents: list[tuple[int, int, int]] = []
    starts = []
    for f, d in enumerate(field_distinct):
        starts.append(len(documents))
        for s, e in spans.get(d, [(0, len(distinct[d]))]):
            documents.append((f, s, e))
    field_starts = np.asarray(starts, dtype=np.int64)
    parts_per_field = np.diff(np.append(field_starts, len(documents)))

    tokenize = make_tokenizer()
    log(f"Montando o índice de campos inteiros ({len(fields.texts):,} campos; só para achar a passagem)...")
    whole_index = BM25Index(Lazy(len(fields.texts), lambda i: tokenize(fields.texts[i])), 1.2, 0.75)
    finder = SourceFinder(fields, whole_index, tokenize)
    log(f"Montando o índice BM25 das partes ({len(documents):,} documentos)...")
    lengths = []

    def part_tokens(i: int) -> list[str]:
        f, s, e = documents[i]
        tokens = tokenize(fields.texts[f][s:e])
        lengths.append(len(tokens))
        return tokens

    index = BM25Index(Lazy(len(documents), part_tokens), args.k1, args.b)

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

    log("Calculando as posições...")
    names = {"campo": "campo", "estrita": "campo_mesmo_projeto", "projeto": "projeto"}
    ranks = {key: [] for key in names}
    started = time.monotonic()
    for number, (project, _, question) in enumerate(queries, start=1):
        tokens = tokenize(question["pergunta"])
        if not index.known_terms(tokens):
            why["pergunta_sem_termo_no_indice"] += 1
        scores = np.maximum.reduceat(index.scores(tokens), field_starts)  # field = best of its parts
        i = number - 1
        ranks["campo"].append(bm25_rank_of(scores, relevant_lists[i]))
        ranks["estrita"].append(bm25_rank_of(scores, own_lists[i]))
        position = fields.project_position.get(project)
        ranks["projeto"].append(None if position is None else bm25_rank_of(fields.project_scores(scores), [position]))
        if number % 2000 == 0:
            elapsed = time.monotonic() - started
            log(f"  {number:,} de {len(queries):,} perguntas | "
                f"~{elapsed / number * (len(queries) - number) / 60:.0f} min restantes")

    if args.por_pergunta:
        with args.por_pergunta.open("w", encoding="utf-8") as output:
            for i, (project, position, question) in enumerate(queries):
                record = {"projeto": project, "indice": position, "hash_pergunta": question_hash(question["pergunta"]),
                          "copias_em_outros_projetos": has_other_copies[i], "tamanho_parte": part}
                for key, name in names.items():
                    record[f"rank_{name}"] = ranks[key][i]
                output.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ stdout: only numbers
    print(f"=== BM25 no acervo original com as partes de até {part} tokens da busca densa: campo e projeto ===")
    print(versions)
    for path in (args.corpus_json, args.dataset_json, meta_path):
        print(f"SHA-256 {path.name}: {sha256(path)}")
    print(f"k1 = {args.k1} | b = {args.b} | texto: minúsculas, sem acentos, sem pontuação, sem stopwords (spaCy), "
          f"letras soltas mantidas")
    split_fields = int(np.sum(parts_per_field > 1))
    print(f"\níndice: {len(fields.texts):,} campos em {len(fields.project_codes):,} projetos | {len(documents):,} "
          f"documentos (campos inteiros e partes) | vocabulário {len(index.vocabulary):,} termos")
    print(f"  campos divididos: {split_fields:,} ({split_fields / len(fields.texts):.1%}) | partes por campo dividido: "
          f"mediana {statistics.median(parts_per_field[parts_per_field > 1]) if split_fields else 0:,.0f}, "
          f"máximo {int(parts_per_field.max()):,}")
    print(f"  tamanho do documento (palavras depois da preparação): mediana {statistics.median(lengths):,.0f} | "
          f"máximo {max(lengths):,}")
    print(f"  divisão: {meta.get('divisao')}")
    print(f"\nperguntas: {len(queries):,} (todas ficam no denominador)")
    print(f"  passagem em nenhum campo do acervo: {why['passagem_em_nenhum_campo']:,}")
    print(f"  passagem só em campos de outros projetos: {why['passagem_so_em_outros_projetos']:,}")
    print(f"  passagem com cópias em campos de outros projetos: {sum(has_other_copies):,}")
    print(f"  pergunta sem nenhum termo no índice: {why['pergunta_sem_termo_no_indice']:,}")

    missing = "não recuperada (nota 0 ou fonte ausente)"
    without = [i for i, other in enumerate(has_other_copies) if not other]
    report("Projeto certo (nota do projeto = melhor nota entre os seus campos)", ranks["projeto"], missing)
    report("Campo certo, qualquer campo que contém a passagem conta", ranks["campo"], missing)
    report("Campo certo, só campos do próprio projeto contam", ranks["estrita"], missing)
    report("Campo certo, sem as perguntas cuja passagem tem cópias em outros projetos",
           [ranks["campo"][i] for i in without], missing)

    # ------------------------------------------------------------ comparison with the other runs
    others = {}
    for label, path, key in (("BM25 inteiro", args.comparar_bm25, "rank_campo"),
                             ("densa 2048", args.comparar_densa, "rank_campo_busca"),
                             (f"densa {part}", args.comparar_densa_partes, "rank_campo_busca")):
        if path is None:
            continue
        old = load_per_question(path, queries)
        if old is None:
            continue
        if key not in old[0]:
            print(f"\n{path.name} não tem {key}: confira se é a saída do sistema certo.")
            continue
        if label.startswith("densa ") and label != "densa 2048" and old[0].get("tamanho_parte") != part:
            print(f"\n{path.name} é de partes de {old[0].get('tamanho_parte')} tokens, não de {part}: fica de fora.")
            continue
        others[label] = [r[key] for r in old]
    if not others:
        return
    mine = ranks["campo"]
    systems = {**others, f"BM25 {part}": mine}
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
    for label in ("BM25 inteiro", f"densa {part}"):
        if label in others:
            old = others[label]
            kept = sum(hit(a, 10) and hit(b, 10) for a, b in zip(old, mine))
            lost = sum(hit(a, 10) and not hit(b, 10) for a, b in zip(old, mine))
            gained = sum(not hit(a, 10) and hit(b, 10) for a, b in zip(old, mine))
            print(f"\nHit@10, {label} × BM25 {part}: os dois acertam {kept:,} | só {label} {lost:,} | "
                  f"só BM25 {part} {gained:,} | nenhum {len(mine) - kept - lost - gained:,}")


if __name__ == "__main__":
    main()
