#!/usr/bin/env python3
"""Dense retrieval experiment: can each question retrieve its passage with embeddings?

Complements bm25_retrieval.py at the passage level only (decided by the author
on 19/11/2026): the same filtered passages ({project: [passages]}), the same
questions of the official dataset ({project: [{pergunta, resposta, passagem}]}),
the same copy rules (any copy of the passage text counts; strict: only copies
from the question's own project) and the same metrics (Hit@k, MRR@10).

Model: embeddinggemma (300M, Google) in the local Ollama, chosen by the author
on 20/11/2026 because it was evaluated on native Brazilian Portuguese tasks
(MTEB-BR, Stekel, 2026: 13th of 93 models, the "knee" of the size × quality
curve). Prompts from the model card:
- passage: "title: none | text: <passage>" (no title, so the passages carry the
  same information as in the BM25 passage index; decided on 20/11/2026);
- question, two variants run side by side (decided on 20/11/2026):
  "task: search result | query: <question>" (the default for retrieval) and
  "task: question answering | query: <question>".
Vectors are L2-normalized, and the score is the cosine similarity (dot product
of the normalized vectors), computed against every passage (exact search, no
approximate index). Every passage gets a score, so every question gets a rank
(there is no "not retrieved" as in BM25, where a score of 0 means no word in
common). Ties are broken by the same stable order as in bm25_retrieval.py:
passages sorted by project code and position in the project's list; identical
texts always tie.

Long passages (decided by the author on 20/11/2026): the model reads at most
2,048 tokens. Nothing is cut. Inputs are sent with truncate=false, so Ollama
refuses a text that does not fit. A refused passage is split into sub-passages:
- its sentences (the same splitter as the passage selection) are counted in
  tokens by Ollama itself (prompt_eval_count, same tokenizer as the model);
- sentences are packed in order while the sum of their counts fits the context
  (2,048 tokens minus the tokens of the prompt prefix, also counted by Ollama),
  with no other size limit;
- the last sentence of a sub-passage is repeated at the start of the next one,
  when it fits with the next sentence;
- a sentence that alone does not fit is split by words (a single sequence with
  no spaces that does not fit is split by characters);
- each sub-passage is a substring of the passage, sent without truncation. The
  sum of the counts is an estimate: if Ollama still refuses a sub-passage, it is
  split in half. So the sub-passages are the ones the model accepted, not
  necessarily the largest that would fit;
- the script checks that every non-blank character of the passage is in some
  sub-passage, and saves the sub-passage spans in the metadata.
Each sub-passage gets a vector, and the score of the passage is the largest
score among its sub-passages. Ranks are computed over the original passages
(a passage takes one position), so the copy rules and the metrics stay the same.
BM25 represents each passage whole; split passages get more than one chance of a
high score, so the results are also shown by passage length (quartiles) and for
the questions whose passage was split.

Identical passage texts are embedded once. The vectors are saved in --vetores
(a folder, ~1.5 GB) with a metadata file; a stopped run continues where it
stopped, and the script refuses to mix vectors of another model, prompt,
splitting rule or passages file. --limite-passagens N embeds only up to N
passages and stops, to measure the speed before the full run.

Usage:
    # speed test: embeds the first N passages and stops (the vectors are kept)
    python dense_retrieval.py passages_filtered_N10.json qa_dataset.json --vetores vectors_embeddinggemma \
        --limite-passagens 1000
    # full run (continues from the saved vectors)
    python dense_retrieval.py passages_filtered_N10.json qa_dataset.json --vetores vectors_embeddinggemma \
        --por-pergunta dense_per_question.jsonl --bm25 bm25_per_question.jsonl > dense_results.txt

stdout gets only aggregated numbers, the versions (Python, NumPy, Ollama), the
model digest and the SHA-256 of the input files. --por-pergunta (optional)
writes, for each question, the project code, its position, a short SHA-256 of
the question text and the ranks for both prompts, with no text. --bm25
(optional) compares, question by question, with the --por-pergunta output of
bm25_retrieval.py (matched by project, position and question hash). Input files
are only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bm25_retrieval import CUTOFFS, MRR_CUTOFF, log, question_hash, sha256
from select_passages import (OllamaTimeout, OllamaUnavailable, ensure_local_url, http_json,
                                  installed_models, sentence_spans)

DOCUMENT_PROMPT = "title: none | text: "
QUERY_PROMPTS = {"busca": "task: search result | query: ", "qa": "task: question answering | query: "}
NUM_CTX = 2048  # embeddinggemma's context window (model card: 2K)
SPLIT_RULE = ("v2: sentenças agrupadas enquanto a soma das contagens de tokens (feitas pelo Ollama) cabe em num_ctx "
              "menos o prefixo; se o modelo recusar o subtrecho, ele é dividido ao meio; 1 sentença repetida na "
              "fronteira; sentença longa dividida por palavras (sequência sem espaços, por caracteres); sem corte; "
              "nota da passagem = maior nota dos subtrechos")
RETRY_WAIT_SECONDS = 10
CONNECTION_RETRIES = 6
WORD = re.compile(r"\S+")


class TooLong(Exception):
    """Ollama refused an input longer than the context window."""


def call_embed(base_url: str, model: str, texts: list[str], timeout: int) -> dict:
    """POST /api/embed without truncation. Retries only connection problems."""
    payload = {"model": model, "input": texts, "truncate": False, "options": {"num_ctx": NUM_CTX}}
    for attempt in range(CONNECTION_RETRIES):
        try:
            return http_json(f"{base_url}/api/embed", payload=payload, timeout=timeout)
        except RuntimeError as error:  # OllamaUnavailable and OllamaTimeout are RuntimeErrors too
            if "context" in str(error).lower():  # "the input length exceeds the context length"
                raise TooLong(str(error)) from error
            if not isinstance(error, OllamaUnavailable) or attempt == CONNECTION_RETRIES - 1:
                raise
            log(f"Ollama indisponível ({error}); nova tentativa em {RETRY_WAIT_SECONDS}s...")
            time.sleep(RETRY_WAIT_SECONDS)
    raise AssertionError("unreachable")


def normalized(response: dict, expected: int) -> np.ndarray:
    vectors = np.asarray(response["embeddings"], dtype=np.float64)
    if vectors.shape[0] != expected:
        raise RuntimeError(f"Ollama devolveu {vectors.shape[0]} vetores para {expected} textos.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError("Ollama devolveu um vetor nulo.")
    return (vectors / norms).astype(np.float32)


class Embedder:
    def __init__(self, base_url: str, model: str, timeout: int) -> None:
        self.base_url, self.model, self.timeout = base_url, model, timeout
        self.overhead = None  # tokens of the document prefix, with the special tokens

    def vectors(self, texts: list[str]) -> np.ndarray:
        return normalized(call_embed(self.base_url, self.model, texts, self.timeout), len(texts))

    def tokens(self, text: str) -> int | None:
        """Tokens Ollama reads for DOCUMENT_PROMPT + text (None if it does not fit the context)."""
        try:
            response = call_embed(self.base_url, self.model, [DOCUMENT_PROMPT + text], self.timeout)
        except TooLong:
            return None
        if "prompt_eval_count" not in response:
            sys.exit("O Ollama não informou o número de tokens (prompt_eval_count) no /api/embed: "
                     "não dá para dividir as passagens longas pela contagem real. Atualize o Ollama.")
        return int(response["prompt_eval_count"])

    def budget(self) -> int:
        if self.overhead is None:
            self.overhead = self.tokens("")
        return NUM_CTX - self.overhead

    def split(self, text: str) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Spans and vectors of the sub-passages of a passage that does not fit (see the module docstring)."""
        budget = self.budget()
        units: list[tuple[int, int, int]] = []  # (start, end, tokens) in the passage text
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
        pieces: list[tuple[int, int, np.ndarray]] = []
        for chunk in chunks:
            pieces += self.verified(text, chunk)
        covered = np.zeros(len(text), dtype=bool)
        for start, end, _ in pieces:
            covered[start:end] = True
        missing = [i for i, c in enumerate(text) if not c.isspace() and not covered[i]]
        if missing:
            sys.exit(f"Erro na divisão: {len(missing)} caracteres da passagem ficaram fora dos subtrechos.")
        return [(start, end) for start, end, _ in pieces], np.vstack([v for _, _, v in pieces])

    def fit_units(self, text: str, start: int, end: int, budget: int) -> list[tuple[int, int, int]]:
        """The span as one unit if it fits; otherwise split by words, in halves, until each half fits."""
        count = self.tokens(text[start:end])
        if count is not None and count - self.overhead <= budget:
            return [(start, end, count - self.overhead)]
        words = [m.span() for m in WORD.finditer(text, start, end)]
        if len(words) >= 2:
            middle = words[len(words) // 2][0]
        elif end - start >= 2:  # one sequence with no spaces (e.g. a huge URL): split by characters
            middle = (start + end) // 2
        else:
            sys.exit("Um único caractere não cabe no contexto do modelo: verifique o arquivo de passagens.")
        return self.fit_units(text, start, middle, budget) + self.fit_units(text, middle, end, budget)

    def verified(self, text: str, chunk: list[tuple[int, int, int]]) -> list[tuple[int, int, np.ndarray]]:
        """(start, end, vector) of the chunk if Ollama accepts it whole; otherwise of its halves
        (the token sum is an estimate). The vectors are kept, so a sub-passage is not embedded again; counting
        the sentences in tokens() still costs one extra call per sentence, only for passages that are split."""
        start, end = chunk[0][0], chunk[-1][1]
        try:
            return [(start, end, self.vectors([DOCUMENT_PROMPT + text[start:end]])[0])]
        except TooLong:
            middle = len(chunk) // 2  # each unit fits alone, so a chunk of one unit is never refused
            return self.verified(text, chunk[:middle]) + self.verified(text, chunk[middle:])


def texts_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class VectorStore:
    """Vectors of a fixed list of texts, filled in order and resumable. A text that was split has a zero row
    in the main file, and its sub-passage vectors in a second file."""

    def __init__(self, folder: Path, name: str, identity: dict) -> None:
        self.data_path = folder / f"{name}.npy"
        self.sub_path = folder / f"{name}_subtrechos.npy"
        self.meta_path = folder / f"{name}.json"
        self.identity = identity
        self.meta = None
        self.vectors = None
        self.sub: list[np.ndarray] = []
        if self.meta_path.exists():
            with self.meta_path.open(encoding="utf-8") as file:
                self.meta = json.load(file)
            different = sorted(k for k, v in identity.items() if self.meta.get(k) != v)
            if different:
                sys.exit(f"{self.meta_path} é de outra configuração ({', '.join(different)}). "
                         "Use outra pasta em --vetores ou apague essa.")
            self.vectors = np.load(self.data_path, mmap_mode="r+")
            if self.meta["subtrechos"]:
                self.sub = list(np.load(self.sub_path)[: self.meta["subtrechos"]])

    @property
    def done(self) -> int:
        return self.meta["feitos"] if self.meta else 0

    def write(self, start: int, vectors: np.ndarray, splits: dict[int, tuple[list, np.ndarray]], total: int) -> None:
        if self.vectors is None:
            self.vectors = np.lib.format.open_memmap(self.data_path, mode="w+", dtype=np.float32,
                                                     shape=(total, vectors.shape[1]))
            self.meta = {**self.identity, "dimensao": int(vectors.shape[1]), "feitos": 0,
                         "subtrechos": 0, "divididas": {}, "intervalos": {}}
        self.vectors[start:start + len(vectors)] = vectors
        self.vectors.flush()
        if splits:
            for i, (spans, sub_vectors) in sorted(splits.items()):
                self.meta["divididas"][str(start + i)] = [len(self.sub), len(sub_vectors)]
                self.meta["intervalos"][str(start + i)] = [list(span) for span in spans]  # character spans
                self.sub += list(sub_vectors)
            temporary = self.sub_path.with_name(self.sub_path.stem + "_tmp.npy")
            np.save(temporary, np.vstack(self.sub))
            temporary.replace(self.sub_path)
            self.meta["subtrechos"] = len(self.sub)
        self.meta["feitos"] = start + len(vectors)
        temporary = self.meta_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(self.meta, file)
        temporary.replace(self.meta_path)  # metadata only says "done" after the vectors are on disk


def embed_batch(embedder: Embedder, texts: list[str], prompt: str, allow_split: bool
                ) -> tuple[np.ndarray, dict[int, tuple[list, np.ndarray]]]:
    """Vectors of a batch. A text that does not fit is split (passages) or stops the run (questions)."""
    try:
        return embedder.vectors([prompt + t for t in texts]), {}
    except TooLong:
        pass
    rows, splits = [], {}
    for i, text in enumerate(texts):  # find which text does not fit
        try:
            rows.append(embedder.vectors([prompt + text])[0])
        except TooLong:
            if not allow_split:
                sys.exit("Uma pergunta não cabe no contexto do modelo: verifique o dataset.")
            spans, sub_vectors = embedder.split(text)  # uses DOCUMENT_PROMPT, the only prompt that splits
            splits[i] = (spans, sub_vectors)
            log(f"Passagem longa dividida em {len(spans)} subtrechos.")
            rows.append(np.zeros(sub_vectors.shape[1], dtype=np.float32))
    return np.vstack(rows), splits


def fill(store: VectorStore, texts: list[str], prompt: str, embedder: Embedder, args, label: str,
         allow_split: bool, stop_at: int | None = None) -> None:
    total = len(texts)
    end = total if stop_at is None else min(stop_at, total)
    if store.done >= end:
        return
    start_count, started = store.done, time.monotonic()
    position = store.done
    while position < end:
        chunk = texts[position:min(position + args.lote, end)]
        vectors, splits = embed_batch(embedder, chunk, prompt, allow_split)
        store.write(position, vectors, splits, total)
        position += len(chunk)
        done_now = position - start_count
        if done_now % (args.lote * 50) < args.lote or position == end:
            rate = done_now / (time.monotonic() - started)
            log(f"  {label}: {position:,} de {total:,} | {rate:.1f} textos/s | "
                f"~{(total - position) / rate / 3600:.1f} h para terminar tudo")


def rank_of(scores: np.ndarray, relevant: list[int]) -> int | None:
    """1-based rank of the best accepted passage; ties broken by passage order. None if the source is missing."""
    if not relevant:
        return None
    best = max(relevant, key=lambda d: (scores[d], -d))
    above = int(np.count_nonzero(scores > scores[best]))
    tied_before = int(np.count_nonzero(scores[:best] == scores[best]))
    return above + tied_before + 1


def report(name: str, ranks: list[int | None]) -> None:
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    print(f"\n{name} ({n:,} perguntas)")
    if not n:
        return
    for k in CUTOFFS:
        hits = sum(r <= k for r in found)
        print(f"  Hit@{k:<3}: {hits / n:.1%} ({hits:,})")
    print(f"  MRR@{MRR_CUTOFF}: {sum(1 / r for r in found if r <= MRR_CUTOFF) / n:.3f}")
    if n - len(found):
        print(f"  fonte ausente do arquivo de passagens: {n - len(found):,}")
    if found:
        median = statistics.median([r if r is not None else float("inf") for r in ranks])
        print(f"  posição: mediana {median:g} | média {statistics.mean(found):.1f} | pior {max(found):,}")


def hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("passagens_json", type=Path, help="Passagens filtradas: {projeto: [passagens]}.")
    parser.add_argument("dataset_json", type=Path, help="Dataset oficial: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--vetores", type=Path, required=True, help="Pasta onde os vetores ficam salvos.")
    parser.add_argument("--modelo", default="embeddinggemma")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--lote", type=int, default=32, help="Textos por chamada ao Ollama (padrão 32).")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--limite-passagens", type=int, help="Só gera os vetores até N passagens e para (teste de tempo).")
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    parser.add_argument("--por-pergunta", type=Path, help="Arquivo JSONL com as posições de cada pergunta (sem texto).")
    parser.add_argument("--bm25", type=Path, help="Saída --por-pergunta do bm25_retrieval.py, para comparar.")
    args = parser.parse_args()
    for name in ("lote", "timeout", "limite_passagens", "limite"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} precisa ser positivo.")
    args.ollama_url = ensure_local_url(args.ollama_url)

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
    embedder = Embedder(args.ollama_url, model_name, args.timeout)

    with args.passagens_json.open(encoding="utf-8") as file:
        passages_file: dict[str, list[str]] = json.load(file)
    passage_owner: list[str] = []
    passage_distinct: list[int] = []      # passage -> index of its text in `distinct`
    distinct: list[str] = []
    distinct_index: dict[str, int] = {}
    passages_by_text: dict[str, list[int]] = defaultdict(list)
    for project in sorted(passages_file):  # same stable order as bm25_retrieval.py
        for passage in passages_file[project]:
            passages_by_text[passage].append(len(passage_owner))
            passage_owner.append(project)
            if passage not in distinct_index:
                distinct_index[passage] = len(distinct)
                distinct.append(passage)
            passage_distinct.append(distinct_index[passage])
    del passages_file
    passage_distinct_array = np.asarray(passage_distinct, dtype=np.int64)
    log(f"Passagens: {len(passage_owner):,} ({len(distinct):,} textos distintos).")

    args.vetores.mkdir(parents=True, exist_ok=True)
    identity = {"modelo": model_name, "digest": digest, "prompt": DOCUMENT_PROMPT, "num_ctx": NUM_CTX,
                "divisao": SPLIT_RULE, "textos": len(distinct), "sha256_textos": texts_hash(distinct)}
    passage_store = VectorStore(args.vetores, "passagens", identity)
    log(f"Vetores das passagens: {passage_store.done:,} de {len(distinct):,} já feitos.")
    fill(passage_store, distinct, DOCUMENT_PROMPT, embedder, args, "passagens", True, args.limite_passagens)
    if args.limite_passagens:
        print(f"Teste de tempo: {passage_store.done:,} de {len(distinct):,} passagens com vetor "
              f"({len(passage_store.meta['divididas']):,} divididas; a estimativa de tempo está no terminal). "
              f"Rode de novo sem --limite-passagens para continuar.")
        return

    with args.dataset_json.open(encoding="utf-8") as file:
        dataset: dict[str, list[dict]] = json.load(file)
    queries = [(project, position, q) for project, questions in dataset.items() for position, q in enumerate(questions)]
    if args.limite:
        queries = queries[: args.limite]
    if not queries:
        sys.exit("Nenhuma pergunta.")
    question_texts = [q["pergunta"] for _, _, q in queries]
    questions_sha = texts_hash(question_texts)
    query_vectors = {}
    for variant, prompt in QUERY_PROMPTS.items():
        store = VectorStore(args.vetores, f"perguntas_{variant}_{questions_sha[:8]}",  # --limite gets its own file
                            {"modelo": model_name, "digest": digest, "prompt": prompt, "num_ctx": NUM_CTX,
                             "textos": len(question_texts), "sha256_textos": questions_sha})
        fill(store, question_texts, prompt, embedder, args, f"perguntas ({variant})", False)
        query_vectors[variant] = np.array(store.vectors)

    log("Calculando as posições...")
    passage_vectors = np.array(passage_store.vectors)  # loaded in memory (~1.5 GB) for the products
    divided = {int(i): tuple(span) for i, span in passage_store.meta["divididas"].items()}
    divided_rows = np.asarray(sorted(divided, key=lambda i: divided[i][0]), dtype=np.int64)
    sub_starts = np.asarray([divided[i][0] for i in divided_rows], dtype=np.int64)
    sub_vectors = np.vstack(passage_store.sub) if passage_store.sub else None

    ranks = {v: {"passagem": [], "estrita": []} for v in QUERY_PROMPTS}
    has_other_copies, why = [], Counter()
    relevant_lists, own_lists = [], []
    for project, _, question in queries:
        relevant = passages_by_text.get(question["passagem"], [])
        own = [d for d in relevant if passage_owner[d] == project]
        relevant_lists.append(relevant)
        own_lists.append(own)
        has_other_copies.append(any(passage_owner[d] != project for d in relevant))
        if not relevant:
            why["passagem_ausente"] += 1
        elif not own:
            why["passagem_so_em_outros_projetos"] += 1
    block = 64
    for variant in QUERY_PROMPTS:
        vectors = query_vectors[variant]
        for start in range(0, len(queries), block):
            batch = vectors[start:start + block]
            scores_block = batch @ passage_vectors.T  # cosine: vectors are normalized
            if sub_vectors is not None:  # a split passage scores the best of its sub-passages
                scores_block[:, divided_rows] = np.maximum.reduceat(batch @ sub_vectors.T, sub_starts, axis=1)
            for offset, distinct_scores in enumerate(scores_block):
                i = start + offset
                scores = distinct_scores[passage_distinct_array]  # one score per passage (copies tie)
                ranks[variant]["passagem"].append(rank_of(scores, relevant_lists[i]))
                ranks[variant]["estrita"].append(rank_of(scores, own_lists[i]))
            if (start // block) % 50 == 0:
                log(f"  {variant}: {min(start + block, len(queries)):,} de {len(queries):,} perguntas")

    if args.por_pergunta:
        with args.por_pergunta.open("w", encoding="utf-8") as output:
            for i, (project, position, question) in enumerate(queries):
                record = {"projeto": project, "indice": position, "hash_pergunta": question_hash(question["pergunta"]),
                          "copias_em_outros_projetos": has_other_copies[i]}
                for variant in QUERY_PROMPTS:
                    record[f"rank_passagem_{variant}"] = ranks[variant]["passagem"][i]
                    record[f"rank_passagem_mesmo_projeto_{variant}"] = ranks[variant]["estrita"][i]
                output.write(json.dumps(record) + "\n")

    print("=== Busca densa (embeddinggemma): recuperação da passagem de cada pergunta ===")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | Ollama {ollama_version}")
    print(f"modelo: {model_name} | digest {digest} | dimensão {passage_store.meta['dimensao']} | num_ctx {NUM_CTX} | "
          f"similaridade do cosseno, busca exata")
    for path in (args.passagens_json, args.dataset_json):
        print(f"SHA-256 {path.name}: {sha256(path)}")
    print(f"passagem: \"{DOCUMENT_PROMPT}<passagem>\"")
    for variant, prompt in QUERY_PROMPTS.items():
        print(f"pergunta ({variant}): \"{prompt}<pergunta>\"")
    print(f"índice: {len(passage_owner):,} passagens filtradas ({len(distinct):,} textos distintos)")
    print(f"passagens longas divididas: {len(divided):,} textos distintos em {len(passage_store.sub):,} subtrechos"
          + (f" (máximo {max(n for _, n in divided.values())} por passagem)" if divided else "")
          + f" | divisão: {SPLIT_RULE}")

    question_split = [distinct_index.get(q["passagem"]) in divided for _, _, q in queries]
    print(f"\nperguntas: {len(queries):,}")
    print(f"  passagem ausente do arquivo de passagens: {why['passagem_ausente']:,}")
    print(f"  passagem só em outros projetos (falha na contagem estrita): {why['passagem_so_em_outros_projetos']:,}")
    print(f"  passagem certa dividida em subtrechos: {sum(question_split):,}")

    without = [i for i, other in enumerate(has_other_copies) if not other]
    for variant, prompt in QUERY_PROMPTS.items():
        print(f"\n=== Pergunta com \"{prompt.strip()}\" ===")
        report("Passagem certa, qualquer cópia do texto conta", ranks[variant]["passagem"])
        report("Passagem certa, só cópias do próprio projeto contam", ranks[variant]["estrita"])
        report("Sem as perguntas cuja passagem tem cópias em outros projetos",
               [ranks[variant]["passagem"][i] for i in without])

    bm25_ranks = load_bm25(args.bm25, queries) if args.bm25 else None
    if bm25_ranks is not None:
        print("\n=== Comparação com o BM25, pergunta a pergunta (passagem, qualquer cópia) ===")
        n = len(queries)
        for k in (1, 10):
            for variant in QUERY_PROMPTS:
                b = [hit(r, k) for r in bm25_ranks]
                d = [hit(r, k) for r in ranks[variant]["passagem"]]
                both = sum(x and y for x, y in zip(b, d))
                only_b = sum(x and not y for x, y in zip(b, d))
                only_d = sum(y and not x for x, y in zip(b, d))
                print(f"  Hit@{k:<2} ({variant}): os dois {both / n:.1%} | só BM25 {only_b / n:.1%} | "
                      f"só densa {only_d / n:.1%} | nenhum {(n - both - only_b - only_d) / n:.1%}")

    lengths = [len(q["passagem"].split()) for _, _, q in queries]
    by_length(lengths, question_split, ranks, bm25_ranks)


def load_bm25(path: Path, queries: list) -> list[int | None] | None:
    bm25 = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            bm25[(record["projeto"], record["indice"])] = record
    result, problems = [], []
    for project, position, question in queries:
        record = bm25.get((project, position))
        if record is None:
            problems.append(f"{project}/{position}: sem registro")
        elif record.get("hash_pergunta") != question_hash(question["pergunta"]):
            problems.append(f"{project}/{position}: hash diferente")
        else:
            result.append(record["rank_passagem"])
    if problems:
        print(f"\nComparação com o BM25 não feita: {len(problems):,} perguntas sem correspondência no arquivo do BM25 "
              f"(ex.: {', '.join(problems[:3])})")
        return None
    return result


def by_length(lengths: list[int], split: list[bool], ranks: dict, bm25_ranks: list | None) -> None:
    """Hit@1 and Hit@10 by length of the question's passage (quartiles, in words), and for split passages."""
    q1, q2, q3 = statistics.quantiles(lengths, n=4, method="inclusive") if len(lengths) > 1 else (lengths[0],) * 3
    groups = [
        (f"1º quartil (até {q1:g} palavras)", [i for i, x in enumerate(lengths) if x <= q1]),
        (f"2º quartil ({q1:g} a {q2:g})", [i for i, x in enumerate(lengths) if q1 < x <= q2]),
        (f"3º quartil ({q2:g} a {q3:g})", [i for i, x in enumerate(lengths) if q2 < x <= q3]),
        (f"4º quartil (mais de {q3:g})", [i for i, x in enumerate(lengths) if x > q3]),
        ("só passagens divididas", [i for i, s in enumerate(split) if s]),
    ]
    systems = ([("BM25", bm25_ranks)] if bm25_ranks is not None else []) + \
              [(f"densa ({v})", ranks[v]["passagem"]) for v in ranks]
    print("\n=== Por tamanho da passagem certa (palavras; quartis das perguntas) — Hit@1 / Hit@10, qualquer cópia ===")
    if bm25_ranks is None:
        print("(sem o BM25: rode com --bm25 para comparar)")
    header = f"{'faixa':<34}{'perguntas':>10}" + "".join(f"{name:>22}" for name, _ in systems)
    print(header)
    print("-" * len(header))
    for label, members in groups:
        cells = ""
        for _, system in systems:
            if members:
                h1 = sum(hit(system[i], 1) for i in members) / len(members)
                h10 = sum(hit(system[i], 10) for i in members) / len(members)
                cells += f"{f'{h1:.1%} / {h10:.1%}':>22}"
            else:
                cells += f"{'—':>22}"
        print(f"{label:<34}{len(members):>10,}{cells}")
    print("Ressalva: as passagens divididas têm mais de uma chance de nota alta (a maior nota dos subtrechos).")


if __name__ == "__main__":
    main()
