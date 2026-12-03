#!/usr/bin/env python3
"""Retrieval over the collection: can each question retrieve the field and the project it came from?

Every question of the official dataset ({project: [{pergunta, resposta,
passagem}]}) is a query, run against the whole collection (the complete corpus
before the passage selection), not only against the selected passages.

Index unit: the field (decided by the author on 02/12/2026). Every text value
of chunks_est, titles and keywords included; metadata (acronyms, names of
leaders) left out. Blank fields are skipped; list values are joined by line
breaks. Fields are ordered by project code and by their order in the project,
and this order breaks ties. No fixed-size splitting: the goal is not to test
different segmentations.

Right answer, at two levels:
- field: a field that contains the question's passage as a literal excerpt,
  checked with text_match from verify_passages.py (exact, or ignoring
  differences in whitespace; passages with " [...] " must have their parts in
  order). Copies (boilerplate): any field that contains the passage counts; in
  the strict count, only fields of the question's own project. Results without
  the questions whose passage has copies in other projects are also reported;
- project: the question's own project. The score of a project is the best
  score among its fields.
To find the fields that contain a passage without reading the whole collection
for every question, only the fields that have the rarest words of the passage
(from the BM25 inverted index) are checked with text_match. If no field of the
question's own project is found that way, the fields of that project are also
checked one by one, and the number of such cases is reported.

Two systems, one per run:
- BM25 (default; Robertson & Zaragoza, 2009), each whole field is a document,
  with the non-negative idf used by Lucene:
      idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
      score(q, d) = sum over distinct terms t of q of
                    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
  k1 = 1.2 and b = 0.75 by default. Scores are summed in float64, over the
  query terms in alphabetical order, so they are the same in every run. Text
  preparation: lowercase, accents removed, punctuation removed, Portuguese
  stopwords removed (spaCy's list, no model needed); no stemming or lemmas;
  single letters are kept (N, P, K, g, m). A field with score 0 (no word in
  common with the question) is not retrieved; a project with score 0 in all its
  fields is not retrieved. A question whose source is not retrieved counts as a
  miss and stays in the denominator.
- dense (--densa): embeddinggemma (300M, Google) in the local Ollama, chosen by
  the author on 20/11/2026 because it was evaluated on native Brazilian
  Portuguese tasks (MTEB-BR, Stekel, 2026). Prompts from the model card:
  field "title: none | text: <field>"; question, two variants run side by side:
  "task: search result | query: <question>" (the default for retrieval) and
  "task: question answering | query: <question>". Vectors are L2-normalized and
  the score is the cosine similarity, computed against every field (exact
  search, no approximate index), so every question gets a rank.
  Long fields: the model reads at most 2,048 tokens, and nothing is cut. Inputs
  are sent with truncate=false, so Ollama refuses a text that does not fit. A
  refused field is split into pieces: its sentences (the splitter of the
  passage selection) are packed in order while the sum of their token counts
  fits the context minus the prompt prefix; the last sentence of a piece is
  repeated at the start of the next one when it fits; a sentence that alone
  does not fit is split by words (a sequence with no spaces, by characters).
  The sentences are counted locally, with the model's own SentencePiece
  tokenizer (--tokenizador, the tokenizer.model of embeddinggemma), instead of
  one Ollama call per sentence (decided by the author on 02/12/2026, to save
  time); Ollama counts only the prompt prefix, once. The local count is
  checked against Ollama on a few fixed sentences (no corpus text), and the
  difference is printed. Ollama has the last word: a piece it refuses is split
  in half. The script checks that every non-blank character of the field is in
  some piece. The score of a split field is the best score of its pieces.
  Identical field texts are embedded once. The vectors are saved in --vetores
  (a folder) with a metadata file; a stopped run continues where it stopped,
  and the script refuses to mix vectors of another model, prompt, splitting
  rule or collection. --limite-campos N embeds only up to N fields and stops,
  to measure the speed before the full run.

Metrics: Hit@1, @5, @10, @100 (share of questions with at least one accepted
document in the top k) and MRR@10. Precision and recall are not used: each
question has one known relevant document, its source; other fields may answer
it but are not known.

stdout gets only aggregated numbers, the versions and the SHA-256 of the input
files. --por-pergunta (optional) writes, for each question, the project code,
its position, a short SHA-256 of the question text and the ranks, with no text.
Input files are only read.

Usage:
    python acervo_retrieval.py corpus.json qa_dataset.json \
        --por-pergunta acervo_bm25_per_question.jsonl > acervo_bm25_results.txt
    # dense: speed test (embeds the first N fields and stops; the vectors are kept)
    python acervo_retrieval.py corpus.json qa_dataset.json --densa --vetores vectors_embeddinggemma \
        --tokenizador embeddinggemma/tokenizer.model --limite-campos 2000
    # dense: full run (continues from the saved vectors)
    python acervo_retrieval.py corpus.json qa_dataset.json --densa --vetores vectors_embeddinggemma \
        --tokenizador embeddinggemma/tokenizer.model \
        --por-pergunta acervo_dense_per_question.jsonl > acervo_dense_results.txt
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
import unicodedata
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from select_passages import (OllamaTimeout, OllamaUnavailable, ensure_local_url, http_json, installed_models,
                             sentence_spans)
from verify_passages import text_match

CUTOFFS = (1, 5, 10, 100)
MRR_CUTOFF = 10
TOKEN = re.compile(r"\w+")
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
ID_FIELDS = {"codigoprojeto", "submissaoid"}
RARE_TERMS = 3  # postings intersected to find the candidate fields of a passage
QUERY_BLOCK = 32


# ---------------------------------------------------------------- shared helpers


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def question_hash(text: str) -> str:
    """Short SHA-256 of the question text: lets other scripts check they are matching the same question."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def texts_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------- BM25


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def make_tokenizer():
    from spacy.lang.pt.stop_words import STOP_WORDS  # only the word list; no model is loaded
    stopwords = {strip_accents(word.lower()) for word in STOP_WORDS}

    def tokenize(text: str) -> list[str]:
        tokens = TOKEN.findall(strip_accents(text.lower()).replace("_", " "))
        return [t for t in tokens if t not in stopwords]

    return tokenize


class BM25Index:
    """Inverted index with the BM25 weight of every (term, document) pair precomputed."""

    def __init__(self, documents: list[list[str]], k1: float, b: float) -> None:
        self.vocabulary: dict[str, int] = {}
        term_ids, doc_ids, tfs = array("i"), array("i"), array("i")
        lengths = np.zeros(len(documents), dtype=np.float64)
        for doc_id, tokens in enumerate(documents):
            lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                term_ids.append(self.vocabulary.setdefault(term, len(self.vocabulary)))
                doc_ids.append(doc_id)
                tfs.append(tf)
        self.n_docs = len(documents)
        terms = np.frombuffer(term_ids, dtype=np.int32)
        order = np.argsort(terms, kind="stable")  # stable: documents stay in order inside each term
        self.doc_ids = np.frombuffer(doc_ids, dtype=np.int32)[order]
        tf = np.frombuffer(tfs, dtype=np.int32)[order].astype(np.float64)
        df = np.bincount(terms, minlength=len(self.vocabulary))
        self.offsets = np.concatenate(([0], np.cumsum(df)))
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
        average = lengths.mean() if self.n_docs else 0.0
        norm = k1 * (1 - b + b * lengths[self.doc_ids] / average)
        self.weights = np.repeat(idf, df) * tf * (k1 + 1) / (tf + norm)  # float64

    def known_terms(self, query: list[str]) -> list[str]:
        return sorted(t for t in set(query) if t in self.vocabulary)

    def scores(self, query: list[str]) -> np.ndarray:
        result = np.zeros(self.n_docs, dtype=np.float64)
        for term in self.known_terms(query):  # fixed order: float sums are the same in every run
            term_id = self.vocabulary[term]
            start, end = self.offsets[term_id], self.offsets[term_id + 1]
            result[self.doc_ids[start:end]] += self.weights[start:end]  # doc ids are unique within a term
        return result


def bm25_rank_of(scores: np.ndarray, relevant: list[int]) -> int | None:
    """1-based rank of the best accepted document, or None if it was not retrieved (score 0).
    Ties are broken by document order."""
    if not relevant:
        return None
    best = max(relevant, key=lambda d: (scores[d], -d))
    if scores[best] <= 0:
        return None
    above = int(np.count_nonzero(scores > scores[best]))
    tied_before = int(np.count_nonzero(scores[:best] == scores[best]))
    return above + tied_before + 1


# ---------------------------------------------------------------- dense: Ollama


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


def dense_rank_of(scores: np.ndarray, relevant: list[int]) -> int | None:
    """1-based rank of the best accepted passage; ties broken by passage order. None if the source is missing."""
    if not relevant:
        return None
    best = max(relevant, key=lambda d: (scores[d], -d))
    above = int(np.count_nonzero(scores > scores[best]))
    tied_before = int(np.count_nonzero(scores[:best] == scores[best]))
    return above + tied_before + 1


# ---------------------------------------------------------------- fields


def first(value) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return "" if value is None else str(value)


class Fields:
    """The content fields of the collection, ordered by project code and by position in the project."""

    def __init__(self, corpus_path: Path) -> None:
        with corpus_path.open(encoding="utf-8") as file:
            corpus = json.load(file)
        self.stats: Counter = Counter()
        self.by_name: Counter = Counter()
        entries = []
        for key, project in corpus.items():
            code = first((project.get("metadados") or {}).get("codigoprojeto")) or key.removesuffix(".json")
            entries.append((code, project))
        codes = Counter(code for code, _ in entries)
        repeated = sorted(code for code, n in codes.items() if n > 1)
        if repeated:
            sys.exit(f"codigoprojeto repetido no corpus ({len(repeated)}): {', '.join(repeated[:10])}.")
        del corpus
        self.texts: list[str] = []
        self.owner: list[str] = []
        self.n_projects = len(entries)
        for code, project in sorted(entries, key=lambda e: e[0]):
            before = len(self.texts)
            for name, value in (project.get("chunks_est") or {}).items():
                if isinstance(value, list):
                    self.stats["campo_em_lista"] += 1
                    value = "\n".join(str(v) for v in value if isinstance(v, str))
                if not isinstance(value, str):
                    self.stats["campo_nao_texto"] += 1
                    continue
                if not value.strip():
                    self.stats["campo_vazio"] += 1
                    continue
                self.texts.append(value)  # unchanged, so text_match sees the original text
                self.owner.append(code)
                self.by_name[name] += 1
            if len(self.texts) == before:
                self.stats["projeto_sem_campo"] += 1
        # Fields of a project are contiguous: the project score is a reduceat over these starts.
        self.project_codes: list[str] = []
        starts: list[int] = []
        for i, code in enumerate(self.owner):
            if not self.project_codes or self.project_codes[-1] != code:
                self.project_codes.append(code)
                starts.append(i)
        self.project_starts = np.asarray(starts, dtype=np.int64)
        self.project_position = {code: i for i, code in enumerate(self.project_codes)}
        self.project_range = {code: (starts[i], starts[i + 1] if i + 1 < len(starts) else len(self.texts))
                              for i, code in enumerate(self.project_codes)}

    def project_scores(self, scores: np.ndarray) -> np.ndarray:
        return np.maximum.reduceat(scores, self.project_starts)


class SourceFinder:
    """The fields that contain a passage, found through the BM25 inverted index and checked with text_match."""

    def __init__(self, fields: Fields, index: BM25Index, tokenize) -> None:
        self.fields, self.index, self.tokenize = fields, index, tokenize
        self.cache: dict[str, tuple[list[int], Counter]] = {}

    def candidates(self, passage: str) -> np.ndarray | None:
        terms = set(self.tokenize(passage))
        if not terms:
            return None
        if any(t not in self.index.vocabulary for t in terms):
            return np.zeros(0, dtype=np.int32)  # a word of the passage is in no field
        ids = sorted((self.index.vocabulary[t] for t in terms),
                     key=lambda t: self.index.offsets[t + 1] - self.index.offsets[t])
        result = None
        for term_id in ids[:RARE_TERMS]:
            docs = self.index.doc_ids[self.index.offsets[term_id]:self.index.offsets[term_id + 1]]
            result = docs if result is None else np.intersect1d(result, docs, assume_unique=True)
        return result

    def find(self, passage: str, project: str) -> tuple[list[int], Counter]:
        """Fields (any project) that contain the passage, and counts about how they were found."""
        if passage not in self.cache:
            notes: Counter = Counter()
            candidates = self.candidates(passage)
            if candidates is None:
                notes["passagem_sem_termos"] += 1
                candidates = np.zeros(0, dtype=np.int32)
            matches = []
            for d in candidates.tolist():
                kind = text_match(passage, self.fields.texts[d])
                if kind != "nao_encontrada":
                    matches.append(d)
                    notes[kind] += 1
            self.cache[passage] = (sorted(matches), notes)
        matches, notes = self.cache[passage]
        notes = Counter(notes)
        if not any(self.fields.owner[d] == project for d in matches) and project in self.fields.project_range:
            start, end = self.fields.project_range[project]  # safety net: read the own project's fields
            extra = [d for d in range(start, end) if text_match(passage, self.fields.texts[d]) != "nao_encontrada"]
            if extra:
                notes["achada_so_na_varredura_do_projeto"] += 1
                matches = sorted(set(matches) | set(extra))
        return matches, notes


# ---------------------------------------------------------------- dense vectors of the fields

# Fixed sentences (not from the corpus) to compare the local token count with Ollama's.
TOKENIZER_CHECK = (
    "A mandioca tolera solos arenosos e de baixa fertilidade.",
    "O cronograma prevê três etapas: diagnóstico, experimentação e validação com produtores.",
    "Avaliar o teor de matéria orgânica (MO) em 12 áreas, com 4 repetições cada.",
)


class LocalCountEmbedder(Embedder):
    """Embedder that counts the tokens of a text locally, with the model's SentencePiece
    tokenizer, instead of calling Ollama. Only the prefix (prompt and special tokens) is counted by Ollama, once."""

    def __init__(self, base_url: str, model: str, timeout: int, tokenizer_path: Path) -> None:
        super().__init__(base_url, model, timeout)
        import sentencepiece
        self.processor = sentencepiece.SentencePieceProcessor(model_proto=tokenizer_path.read_bytes())

    def local(self, text: str) -> int:
        return len(self.processor.encode(text))

    def tokens(self, text: str) -> int | None:
        if self.overhead is None:
            self.overhead = super().tokens("")  # prefix with special tokens, counted by Ollama
        return self.overhead + self.local(text)

    def check(self) -> list[tuple[int, int]]:
        """(Ollama, local) token counts of the fixed sentences, both with the prefix."""
        return [(super(LocalCountEmbedder, self).tokens(s), self.tokens(s)) for s in TOKENIZER_CHECK]


class VectorStore:
    """Vectors of a fixed list of texts (fields or questions), filled in order and resumable. A split text
    has a zero row in the main file; the vectors of its pieces go to one file per batch in a subfolder,
    appended, instead of one file rewritten at every batch."""

    def __init__(self, folder: Path, name: str, identity: dict) -> None:
        self.data_path = folder / f"{name}.npy"
        self.parts_dir = folder / f"{name}_subtrechos"
        self.meta_path = folder / f"{name}.json"
        self.identity = identity
        self.meta = None
        self.vectors = None
        if self.meta_path.exists():
            with self.meta_path.open(encoding="utf-8") as file:
                self.meta = json.load(file)
            different = sorted(k for k, v in identity.items() if self.meta.get(k) != v)
            if different:
                sys.exit(f"{self.meta_path} é de outra configuração ({', '.join(different)}). "
                         "Use outra pasta em --vetores ou apague os arquivos dos campos.")
            self.vectors = np.load(self.data_path, mmap_mode="r+")

    @property
    def done(self) -> int:
        return self.meta["feitos"] if self.meta else 0

    def write(self, start: int, vectors: np.ndarray, splits: dict, total: int) -> None:
        if self.vectors is None:
            self.vectors = np.lib.format.open_memmap(self.data_path, mode="w+", dtype=np.float32,
                                                     shape=(total, vectors.shape[1]))
            self.meta = {**self.identity, "dimensao": int(vectors.shape[1]), "feitos": 0,
                         "subtrechos": 0, "partes": 0, "divididas": {}, "intervalos": {}}
        self.vectors[start:start + len(vectors)] = vectors
        self.vectors.flush()
        if splits:
            pieces = []
            for i, (spans, sub_vectors) in sorted(splits.items()):
                self.meta["divididas"][str(start + i)] = [self.meta["subtrechos"] + sum(len(p) for p in pieces),
                                                          len(sub_vectors)]
                self.meta["intervalos"][str(start + i)] = [list(span) for span in spans]
                pieces.append(np.asarray(sub_vectors, dtype=np.float32))
            part = np.vstack(pieces)
            self.parts_dir.mkdir(exist_ok=True)
            temporary = self.parts_dir / f"{self.meta['partes']:06d}_tmp.npy"
            np.save(temporary, part)
            temporary.replace(self.parts_dir / f"{self.meta['partes']:06d}.npy")
            self.meta["partes"] += 1
            self.meta["subtrechos"] += len(part)
        self.meta["feitos"] = start + len(vectors)
        temporary = self.meta_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(self.meta, file)
        temporary.replace(self.meta_path)  # metadata only says "done" after the vectors are on disk

    def sub_vectors(self) -> np.ndarray | None:
        if not self.meta or not self.meta["partes"]:
            return None
        parts = [np.load(self.parts_dir / f"{i:06d}.npy") for i in range(self.meta["partes"])]
        result = np.vstack(parts)
        if len(result) != self.meta["subtrechos"]:
            sys.exit(f"Subtrechos salvos ({len(result):,}) não batem com os metadados ({self.meta['subtrechos']:,}).")
        return result


# ---------------------------------------------------------------- reports


def report(name: str, ranks: list[int | None], missing_label: str) -> None:
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    print(f"\n{name} ({n:,} perguntas)")
    if not n:
        return
    for k in CUTOFFS:
        hits = sum(r <= k for r in found)
        print(f"  Hit@{k:<3}: {hits / n:.1%} ({hits:,})")
    print(f"  MRR@{MRR_CUTOFF}: {sum(1 / r for r in found if r <= MRR_CUTOFF) / n:.3f}")
    print(f"  {missing_label}: {n - len(found):,}")
    if found:
        median = statistics.median([r if r is not None else float("inf") for r in ranks])
        median_text = "não recuperada" if median == float("inf") else f"{median:g}"
        print(f"  posição: mediana {median_text} | média das recuperadas {statistics.mean(found):.1f} | "
              f"pior recuperada {max(found):,}")


def load_per_question(path: Path, queries: list) -> list[dict] | None:
    """Records of a --por-pergunta file, in the order of the queries, or None if any does not match."""
    old = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            old[(record["projeto"], record["indice"])] = record
    result, problems = [], []
    for project, position, question in queries:
        record = old.get((project, position))
        if record is None:
            problems.append(f"{project}/{position}: sem registro")
        elif record.get("hash_pergunta") != question_hash(question["pergunta"]):
            problems.append(f"{project}/{position}: hash diferente")
        else:
            result.append(record)
    if problems:
        print(f"\n{len(problems):,} perguntas sem correspondência em {path.name} "
              f"(ex.: {', '.join(problems[:3])})")
        return None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="Corpus completo anterior à seleção (chunks_est e metadados).")
    parser.add_argument("dataset_json", type=Path, help="Dataset oficial: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--densa", action="store_true", help="Busca densa (embeddinggemma) em vez do BM25.")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--vetores", type=Path, help="Pasta dos vetores (campos e perguntas). Só com --densa.")
    parser.add_argument("--tokenizador", type=Path,
                        help="tokenizer.model do embeddinggemma (SentencePiece), para contar os tokens localmente. "
                             "Só com --densa.")
    parser.add_argument("--modelo", default="embeddinggemma")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--lote", type=int, default=32, help="Textos por chamada ao Ollama (padrão 32).")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--limite-campos", type=int, help="Só gera os vetores até N campos e para (teste de tempo).")
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    parser.add_argument("--por-pergunta", type=Path, help="Arquivo JSONL com as posições de cada pergunta (sem texto).")
    args = parser.parse_args()
    if args.k1 <= 0:
        parser.error("--k1 precisa ser maior que 0.")
    if not 0 <= args.b <= 1:
        parser.error("--b precisa estar entre 0 e 1.")
    for name in ("lote", "timeout", "limite_campos", "limite"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} precisa ser positivo.")
    if args.densa and (args.vetores is None or args.tokenizador is None):
        parser.error("--densa precisa de --vetores e de --tokenizador.")
    if not args.densa and (args.vetores or args.limite_campos or args.tokenizador):
        parser.error("--vetores, --tokenizador e --limite-campos só valem com --densa.")
    if args.tokenizador and not args.tokenizador.is_file():
        parser.error(f"Tokenizador não encontrado: {args.tokenizador}")

    import spacy
    versions = f"Python {platform.python_version()} | NumPy {np.__version__} | spaCy {spacy.__version__}"

    if args.densa:  # check Ollama before the slow steps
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
        versions += f" | Ollama {ollama_version}"
        embedder = LocalCountEmbedder(args.ollama_url, model_name, args.timeout, args.tokenizador)
        tokenizer_sha = sha256(args.tokenizador)
        tokenizer_check = embedder.check()
        log("Conferência do tokenizador (Ollama × local): "
            + ", ".join(f"{a} × {b}" for a, b in tokenizer_check))

    log("Carregando os campos do acervo...")
    fields = Fields(args.corpus_json)
    log(f"Campos: {len(fields.texts):,} em {len(fields.project_codes):,} projetos. Preparando o texto...")
    tokenize = make_tokenizer()
    field_tokens = [tokenize(text) for text in fields.texts]
    log("Montando o índice BM25 (usado também para achar os campos de cada passagem)...")
    index = BM25Index(field_tokens, args.k1, args.b)
    token_lengths = [len(t) for t in field_tokens]
    del field_tokens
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
        if len(own) > 1:
            why["passagem_em_mais_de_um_campo_do_projeto"] += 1
        if project not in fields.project_position:
            why["projeto_sem_campos_no_acervo"] += 1

    names = {"campo": "campo", "estrita": "campo_mesmo_projeto", "projeto": "projeto"}
    if args.densa:
        variants = list(QUERY_PROMPTS)
        ranks = {v: {key: [] for key in names} for v in variants}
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
        split_rule = f"{SPLIT_RULE} | contagem local (SentencePiece, tokenizer.model SHA-256 {tokenizer_sha[:16]})"
        identity = {"modelo": model_name, "digest": digest, "prompt": DOCUMENT_PROMPT, "num_ctx": NUM_CTX,
                    "divisao": split_rule, "textos": len(distinct), "sha256_textos": texts_hash(distinct)}
        store = VectorStore(args.vetores, "campos_acervo", identity)
        log(f"Vetores dos campos: {store.done:,} de {len(distinct):,} já feitos.")
        fill(store, distinct, DOCUMENT_PROMPT, embedder, args, "campos", True, args.limite_campos)
        if args.limite_campos:
            print(f"Teste de tempo: {store.done:,} de {len(distinct):,} campos com vetor "
                  f"({len(store.meta['divididas']):,} divididos em {store.meta['subtrechos']:,} pedaços; "
                  f"a estimativa de tempo está no terminal). Rode de novo sem --limite-campos para continuar.")
            return

        question_texts = [q["pergunta"] for _, _, q in queries]
        questions_sha = texts_hash(question_texts)
        query_vectors = {}
        for variant, prompt in QUERY_PROMPTS.items():
            qstore = VectorStore(args.vetores, f"perguntas_{variant}_{questions_sha[:8]}",
                                 {"modelo": model_name, "digest": digest, "prompt": prompt, "num_ctx": NUM_CTX,
                                  "textos": len(question_texts), "sha256_textos": questions_sha})
            reused = qstore.done == len(question_texts)
            fill(qstore, question_texts, prompt, embedder, args, f"perguntas ({variant})", False)
            query_vectors[variant] = np.array(qstore.vectors, dtype=np.float32)
            why[f"vetores_perguntas_{variant}_{'reaproveitados' if reused else 'gerados'}"] += 1

        log("Calculando as posições...")
        field_vectors = np.array(store.vectors, dtype=np.float32)
        divided = {int(i): tuple(v) for i, v in store.meta["divididas"].items()}
        divided_rows = np.asarray(sorted(divided, key=lambda i: divided[i][0]), dtype=np.int64)
        sub_starts = np.asarray([divided[i][0] for i in divided_rows], dtype=np.int64)
        sub_vectors = store.sub_vectors()
        for variant in variants:
            vectors = query_vectors[variant]
            for start in range(0, len(queries), QUERY_BLOCK):
                batch = vectors[start:start + QUERY_BLOCK]
                block = batch @ field_vectors.T  # cosine: vectors are normalized
                if sub_vectors is not None:  # a split field scores the best of its pieces
                    block[:, divided_rows] = np.maximum.reduceat(batch @ sub_vectors.T, sub_starts, axis=1)
                for offset, distinct_scores in enumerate(block):
                    i = start + offset
                    project = queries[i][0]
                    scores = distinct_scores[field_distinct_array]  # one score per field (identical texts tie)
                    ranks[variant]["campo"].append(dense_rank_of(scores, relevant_lists[i]))
                    ranks[variant]["estrita"].append(dense_rank_of(scores, own_lists[i]))
                    position = fields.project_position.get(project)
                    ranks[variant]["projeto"].append(
                        None if position is None else dense_rank_of(fields.project_scores(scores), [position]))
                if (start // QUERY_BLOCK) % 100 == 0:
                    log(f"  {variant}: {min(start + QUERY_BLOCK, len(queries)):,} de {len(queries):,} perguntas")
        split_source = sum(any(field_distinct[d] in divided for d in own) for own in own_lists)
    else:
        variants = ["bm25"]
        ranks = {"bm25": {key: [] for key in names}}
        started = time.monotonic()
        for number, (project, _, question) in enumerate(queries, start=1):
            tokens = tokenize(question["pergunta"])
            if not index.known_terms(tokens):
                why["pergunta_sem_termo_no_indice"] += 1
            scores = index.scores(tokens)
            i = number - 1
            ranks["bm25"]["campo"].append(bm25_rank_of(scores, relevant_lists[i]))
            ranks["bm25"]["estrita"].append(bm25_rank_of(scores, own_lists[i]))
            position = fields.project_position.get(project)
            ranks["bm25"]["projeto"].append(
                None if position is None else bm25_rank_of(fields.project_scores(scores), [position]))
            if number % 2000 == 0:
                elapsed = time.monotonic() - started
                log(f"  {number:,} de {len(queries):,} perguntas | "
                    f"~{elapsed / number * (len(queries) - number) / 60:.0f} min restantes")

    if args.por_pergunta:
        with args.por_pergunta.open("w", encoding="utf-8") as output:
            for i, (project, position, question) in enumerate(queries):
                record = {"projeto": project, "indice": position, "hash_pergunta": question_hash(question["pergunta"]),
                          "copias_em_outros_projetos": has_other_copies[i]}
                for variant in variants:
                    suffix = "" if variant == "bm25" else f"_{variant}"
                    for key, name in names.items():
                        record[f"rank_{name}{suffix}"] = ranks[variant][key][i]
                output.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ stdout: only numbers
    system = "busca densa (embeddinggemma)" if args.densa else "BM25"
    print(f"=== Busca no acervo original, {system}: recuperação do campo e do projeto de cada pergunta ===")
    print(versions)
    for path in (args.corpus_json, args.dataset_json):
        print(f"SHA-256 {path.name}: {sha256(path)}")
    if args.densa:
        print(f"modelo: {model_name} | digest {digest} | dimensão {store.meta['dimensao']} | num_ctx {NUM_CTX} | "
              f"similaridade do cosseno, busca exata")
        print(f"campo: \"{DOCUMENT_PROMPT}<campo>\"")
        for variant, prompt in QUERY_PROMPTS.items():
            print(f"pergunta ({variant}): \"{prompt}<pergunta>\"")
    else:
        print(f"k1 = {args.k1} | b = {args.b} | texto: minúsculas, sem acentos, sem pontuação, sem stopwords (spaCy), "
              f"letras soltas mantidas")

    chars = [len(t) for t in fields.texts]
    print(f"\níndice: {len(fields.texts):,} campos de conteúdo (chunks_est, com títulos e palavras-chave; sem metadados) "
          f"em {len(fields.project_codes):,} de {fields.n_projects:,} projetos | {sum(chars):,} caracteres")
    print(f"  tamanho do campo (caracteres): mediana {statistics.median(chars):,.0f} | "
          f"p90 {sorted(chars)[int(0.9 * len(chars))]:,} | máximo {max(chars):,}")
    print(f"  tamanho do campo (palavras depois da preparação do BM25): mediana {statistics.median(token_lengths):,.0f} | "
          f"máximo {max(token_lengths):,} | vocabulário {len(index.vocabulary):,} termos")
    print("  campos por nome: " + " | ".join(f"{name} {n:,}" for name, n in sorted(fields.by_name.items())))
    for label, key in (("campos vazios (fora do índice)", "campo_vazio"), ("campos que não são texto", "campo_nao_texto"),
                       ("campos em forma de lista (partes juntadas)", "campo_em_lista"),
                       ("projetos sem nenhum campo de conteúdo", "projeto_sem_campo")):
        if fields.stats[key]:
            print(f"  {label}: {fields.stats[key]:,}")
    if args.densa:
        n_split = len(divided)
        print(f"  textos distintos: {len(distinct):,} | divididos por não caberem no modelo: {n_split:,} "
              f"({n_split / len(distinct):.1%}), em {store.meta['subtrechos']:,} pedaços"
              + (f" (máximo {max(n for _, n in divided.values())} por campo)" if divided else ""))
        print(f"  divisão: {split_rule}")
        print(f"  tokenizador local: SHA-256 {tokenizer_sha} | conferência com o Ollama em {len(TOKENIZER_CHECK)} frases "
              f"fixas (Ollama × local, com o prefixo): " + ", ".join(f"{a} × {b}" for a, b in tokenizer_check))

    print(f"\nperguntas: {len(queries):,} (todas ficam no denominador)")
    checks = (
        ("passagem em nenhum campo do acervo", "passagem_em_nenhum_campo"),
        ("passagem só em campos de outros projetos (falha na contagem estrita)", "passagem_so_em_outros_projetos"),
        ("projeto da pergunta sem campos no acervo", "projeto_sem_campos_no_acervo"),
        ("passagem em mais de um campo do próprio projeto", "passagem_em_mais_de_um_campo_do_projeto"),
        ("passagem sem nenhum termo depois da preparação", "passagem_sem_termos"),
        ("campo do próprio projeto achado só na varredura do projeto", "achada_so_na_varredura_do_projeto"),
        ("pergunta sem nenhum termo no índice", "pergunta_sem_termo_no_indice"),
    )
    for label, key in checks:
        print(f"  {label}: {why[key]:,}")
    print(f"  campos casados com a passagem (contando cópias): exatos {why['exata']:,} | "
          f"só ignorando espaços {why['ignorando_espacos']:,} (somados por pergunta)")
    print(f"  passagem com cópias em campos de outros projetos: {sum(has_other_copies):,}")
    if args.densa:
        print(f"  campo certo (do próprio projeto) dividido em pedaços: {split_source:,}")
        for variant in variants:
            for state in ("reaproveitados", "gerados"):
                if why[f"vetores_perguntas_{variant}_{state}"]:
                    print(f"  vetores das perguntas ({variant}): {state}")

    missing = "fonte ausente do índice" if args.densa else "não recuperada (nota 0 ou fonte ausente)"
    without = [i for i, other in enumerate(has_other_copies) if not other]
    for variant in variants:
        if args.densa:
            print(f"\n=== Pergunta com \"{QUERY_PROMPTS[variant].strip()}\" ===")
        report("Projeto certo (nota do projeto = melhor nota entre os seus campos)", ranks[variant]["projeto"], missing)
        report("Campo certo, qualquer campo que contém a passagem conta", ranks[variant]["campo"], missing)
        report("Campo certo, só campos do próprio projeto contam", ranks[variant]["estrita"], missing)
        report(f"Campo certo, sem as perguntas cuja passagem tem cópias em outros projetos",
               [ranks[variant]["campo"][i] for i in without], missing)


if __name__ == "__main__":
    main()
