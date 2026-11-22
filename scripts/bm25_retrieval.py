#!/usr/bin/env python3
"""BM25 retrieval experiment: can each question retrieve its project and its passage?

Two indexes:
- passages: each passage of the filtered passages file ({project: [passages]})
  is a document;
- projects: one document per project, built from the complete corpus before the
  passage selection (--corpus), as decided
  by the author on 18/11/2026: the text values of the metadados (acronyms,
  names of the leaders) and of all chunks_est fields (title, summary, general
  objective, keywords, titles and descriptions of action plans, activities and
  results, and any other text field), joined by line breaks. The titles skipped
  by the selection are included, because they help find the project by its
  theme. Field names stay out of the text. The project code and the submission
  id are kept only as identifiers, not indexed. chunks_sem, if present, is not used.
Every question of the official dataset ({project: [{pergunta, resposta,
passagem}]}) is a query. The right answer is the question's own project, and
the passage it was generated from. Passages with the same text appear in more
than one place (boilerplate): retrieving any passage with the same text counts
as a hit, and the number of such cases is reported. A second, strict count
accepts only copies from the question's own project.

Metric names: Hit@k is the share of questions with at least one accepted
document in the top k. For projects (one relevant document per question) it is
the same number as Recall@k; for passages with copies it is not, so Hit@k is
the right name there.

Text preparation (decided by the author on 18/11/2026): lowercase, accents
removed, punctuation removed, Portuguese stopwords removed (spaCy's list, no
model needed). No stemming or lemmas. Single letters are kept (N, P, K, g, m).

BM25 (Robertson & Zaragoza, 2009), with the non-negative idf used by Lucene:
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(q, d) = sum over distinct terms t of q of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
k1 = 1.2 and b = 0.75 by default. Scores are summed in float64, over the query
terms in alphabetical order, so they are the same in every run.

Retrieved and not retrieved: as in any BM25 system, a document with score 0
(no word in common with the question) is not retrieved. When the best
accepted document has score 0, or the source is missing from the index, the
question counts as a miss (no position; adds 0 to Hit@k and MRR) and stays in
the denominator. Ties among retrieved documents are broken by a stable order:
passages sorted by project code and position in the project's list, projects
by code. Identical passages always tie, so in the strict count a copy from
another project placed earlier in that order comes first; the results without
questions whose passage has copies in other projects are also reported.

Usage:
    python bm25_retrieval.py passages_filtered_N10.json qa_dataset.json --corpus corpus.json \
        --por-pergunta bm25_per_question.jsonl > bm25_results.txt

stdout gets only aggregated numbers, plus the versions of Python, NumPy and
spaCy and the SHA-256 of the input files. --por-pergunta (optional) writes, for
each question, the project code, its position in the project's list, a short
SHA-256 of the question text (hash_pergunta) and the ranks (null = not
retrieved), with no text. --falhas (optional) writes the
questions whose project or passage (any copy or strict) was not retrieved or
fell outside the top 100, with the texts (question, right passage, first
retrieved passage), for the author to read. --documentos-projeto (optional)
writes the project documents ({"id", "submissao", "texto"}, one JSON per line),
to check what was indexed. Input files are only read.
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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CUTOFFS = (1, 5, 10, 100)
MRR_CUTOFF = 10
FAILURE_CUTOFF = 100
TOKEN = re.compile(r"\w+")
ID_FIELDS = {"codigoprojeto", "submissaoid"}  # identifiers: kept apart, not indexed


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


def first(value) -> str:
    """Metadata values are lists with one string."""
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return "" if value is None else str(value)


def project_documents(corpus_path: Path) -> tuple[list[dict], Counter]:
    """One document per project, sorted by code: the text values of the metadados (except ids)
    and of every chunks_est field, joined by line breaks."""
    with corpus_path.open(encoding="utf-8") as file:
        corpus = json.load(file)
    documents, stats = [], Counter()
    for key, project in corpus.items():
        metadata = project.get("metadados") or {}
        code = first(metadata.get("codigoprojeto")) or key.removesuffix(".json")
        if code != key.removesuffix(".json"):
            stats["codigo_diferente_do_nome"] += 1
        texts = []
        values = [value for name, value in metadata.items() if name not in ID_FIELDS]
        values += list((project.get("chunks_est") or {}).values())
        for value in values:
            parts = value if isinstance(value, list) else [value]
            texts.extend(str(part).strip() for part in parts if isinstance(part, str) and part.strip())
        if not texts:
            stats["sem_texto"] += 1
        documents.append({"id": code, "submissao": first(metadata.get("submissaoid")), "texto": "\n".join(texts)})
    repeated = [code for code, count in Counter(d["id"] for d in documents).items() if count > 1]
    if repeated:
        sys.exit(f"codigoprojeto repetido no corpus ({len(repeated)}): {', '.join(sorted(repeated)[:10])}. "
                 "Verifique antes de rodar.")
    documents.sort(key=lambda d: d["id"])
    return documents, stats


def rank_of(scores: np.ndarray, relevant: list[int]) -> int | None:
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


def report(name: str, ranks: list[int | None]) -> None:
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    print(f"\n{name} ({n:,} perguntas)")
    for k in CUTOFFS:
        hits = sum(r <= k for r in found)
        print(f"  Hit@{k:<3}: {hits / n:.1%} ({hits:,})")
    mrr = sum(1 / r for r in found if r <= MRR_CUTOFF) / n
    print(f"  MRR@{MRR_CUTOFF}: {mrr:.3f}")
    print(f"  não recuperada (nota 0 ou fonte ausente): {n - len(found):,}")
    # Misses count as the worst position for the median.
    median = statistics.median([r if r is not None else float("inf") for r in ranks])
    median_text = "não recuperada" if median == float("inf") else f"{median:g}"
    if found:
        print(f"  posição: mediana {median_text} | média das recuperadas {statistics.mean(found):.1f} | "
              f"pior recuperada {max(found):,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("passagens_json", type=Path, help="Passagens filtradas: {projeto: [passagens]}.")
    parser.add_argument("dataset_json", type=Path, help="Dataset oficial: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--corpus", type=Path, required=True,
                        help="Corpus completo anterior à seleção, para o índice de projetos.")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--por-pergunta", type=Path, help="Arquivo JSONL com as posições de cada pergunta (sem texto).")
    parser.add_argument("--documentos-projeto", type=Path, help="Arquivo JSONL com os documentos de projeto indexados.")
    parser.add_argument("--falhas", type=Path,
                        help="Arquivo JSONL com as perguntas cujo projeto ou passagem não foi recuperado ou ficou fora "
                             "do top 100, com os textos (pergunta, passagem certa e 1ª passagem recuperada) para leitura.")
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    args = parser.parse_args()
    if args.k1 <= 0:
        parser.error("--k1 precisa ser maior que 0.")
    if not 0 <= args.b <= 1:
        parser.error("--b precisa estar entre 0 e 1.")
    if args.limite is not None and args.limite <= 0:
        parser.error("--limite precisa ser positivo.")

    import spacy
    versions = f"Python {platform.python_version()} | NumPy {np.__version__} | spaCy {spacy.__version__}"
    log("Calculando o SHA-256 dos arquivos de entrada...")
    hashes = {path.name: sha256(path) for path in (args.passagens_json, args.dataset_json, args.corpus)}

    tokenize = make_tokenizer()
    with args.passagens_json.open(encoding="utf-8") as file:
        passages_file: dict[str, list[str]] = json.load(file)
    with args.dataset_json.open(encoding="utf-8") as file:
        dataset: dict[str, list[dict]] = json.load(file)

    log("Preparando o texto das passagens...")
    passage_owner: list[str] = []
    passage_text: list[str] = []
    passage_tokens: list[list[str]] = []
    passages_by_text: dict[str, list[int]] = defaultdict(list)
    for project in sorted(passages_file):  # stable order: project code, then position in the project's list
        for passage in passages_file[project]:
            passages_by_text[passage].append(len(passage_tokens))
            passage_owner.append(project)
            passage_text.append(passage)
            passage_tokens.append(tokenize(passage))
    del passages_file

    log("Montando os documentos de projeto a partir do corpus completo...")
    documents, document_stats = project_documents(args.corpus)
    if args.documentos_projeto:
        with args.documentos_projeto.open("w", encoding="utf-8") as file:
            for document in documents:
                file.write(json.dumps(document, ensure_ascii=False) + "\n")
    project_tokens = [tokenize(document["texto"]) for document in documents]
    project_number = {document["id"]: i for i, document in enumerate(documents)}

    log(f"Passagens: {len(passage_tokens):,} | projetos: {len(documents):,}. Montando os índices...")
    passage_index = BM25Index(passage_tokens, args.k1, args.b)
    project_index = BM25Index(project_tokens, args.k1, args.b)
    log(f"Vocabulário: passagens {len(passage_index.vocabulary):,} termos | projetos {len(project_index.vocabulary):,} termos.")

    queries = [(project, position, q) for project, questions in dataset.items() for position, q in enumerate(questions)]
    if args.limite:
        queries = queries[: args.limite]
    project_ranks, passage_ranks, strict_ranks, has_other_copies = [], [], [], []
    why = Counter()  # reasons for a miss, and other counts
    output = args.por_pergunta.open("w", encoding="utf-8") if args.por_pergunta else None
    failures = args.falhas.open("w", encoding="utf-8") if args.falhas else None
    started = time.monotonic()
    for number, (project, position, question) in enumerate(queries, start=1):
        tokens = tokenize(question["pergunta"])
        if not tokens:
            why["pergunta_vazia"] += 1

        # Project level, independent of the passage level.
        project_scores = project_index.scores(tokens)
        if project in project_number:
            project_rank = rank_of(project_scores, [project_number[project]])
            if project_rank is None:
                why["projeto_nota_zero"] += 1
        else:
            project_rank = None
            why["projeto_ausente"] += 1
        if not project_index.known_terms(tokens):
            why["pergunta_sem_termo_no_indice_de_projetos"] += 1

        # Passage level: any copy, and only copies from the question's own project.
        passage_scores = passage_index.scores(tokens)
        relevant = passages_by_text.get(question["passagem"], [])
        own_copies = [d for d in relevant if passage_owner[d] == project]
        other_copies = any(passage_owner[d] != project for d in relevant)
        if not relevant:
            why["passagem_ausente"] += 1
        elif not own_copies:
            why["passagem_so_em_outros_projetos"] += 1
        if len(relevant) > 1:
            why["copias_so_no_mesmo_projeto" if not other_copies else "copias_em_outros_projetos"] += 1
        passage_rank = rank_of(passage_scores, relevant)
        strict_rank = rank_of(passage_scores, own_copies)
        if relevant and passage_rank is None:
            why["passagem_nota_zero"] += 1
        if not passage_index.known_terms(tokens):
            why["pergunta_sem_termo_no_indice_de_passagens"] += 1

        project_ranks.append(project_rank)
        passage_ranks.append(passage_rank)
        strict_ranks.append(strict_rank)
        has_other_copies.append(other_copies)
        if output:
            output.write(json.dumps({"projeto": project, "indice": position,
                                     "hash_pergunta": question_hash(question["pergunta"]), "rank_projeto": project_rank,
                                     "rank_passagem": passage_rank, "rank_passagem_mesmo_projeto": strict_rank,
                                     "copias_em_outros_projetos": other_copies}) + "\n")
        missed = {name: rank for name, rank in (("projeto", project_rank), ("passagem", passage_rank),
                                                ("passagem_mesmo_projeto", strict_rank))
                  if rank is None or rank > FAILURE_CUTOFF}
        if failures and missed:
            top_passage = int(np.argmax(passage_scores))  # first maximum: same tie rule as rank_of
            top_project = int(np.argmax(project_scores))
            failures.write(json.dumps({
                "projeto": project, "indice": position, "falhou_em": sorted(missed),
                "rank_projeto": project_rank, "rank_passagem": passage_rank,
                "rank_passagem_mesmo_projeto": strict_rank,
                "pergunta": question["pergunta"], "resposta": question.get("resposta", ""),
                "passagem_certa": question["passagem"], "termos_da_pergunta": tokens,
                "primeira_passagem_recuperada": passage_text[top_passage] if passage_scores[top_passage] > 0 else None,
                "projeto_da_primeira_passagem": passage_owner[top_passage] if passage_scores[top_passage] > 0 else None,
                "primeiro_projeto_recuperado": documents[top_project]["id"] if project_scores[top_project] > 0 else None,
            }, ensure_ascii=False) + "\n")
        if number % 1000 == 0:
            elapsed = time.monotonic() - started
            log(f"  {number:,} de {len(queries):,} perguntas | ~{elapsed / number * (len(queries) - number) / 60:.0f} min restantes")
    if output:
        output.close()
    if failures:
        failures.close()

    lengths = [len(tokens) for tokens in project_tokens]
    print("=== BM25: recuperação do projeto e da passagem de cada pergunta ===")
    print(versions)
    for name, digest in hashes.items():
        print(f"SHA-256 {name}: {digest}")
    print(f"k1 = {args.k1} | b = {args.b} | texto: minúsculas, sem acentos, sem pontuação, sem stopwords (spaCy), "
          f"letras soltas mantidas")
    print(f"índice de passagens: {passage_index.n_docs:,} passagens filtradas | vocabulário {len(passage_index.vocabulary):,} termos")
    distinct = len(passages_by_text)
    print(f"  passagens com texto repetido: {passage_index.n_docs - distinct:,} cópias a mais ({distinct:,} textos distintos)")
    print(f"índice de projetos: {project_index.n_docs:,} projetos do corpus completo (metadados sem os códigos e todos os campos de chunks_est, "
          f"com títulos e palavras-chave) | vocabulário {len(project_index.vocabulary):,} termos")
    print(f"  tamanho do documento (palavras depois da preparação): mediana {statistics.median(lengths):.0f} | "
          f"mínimo {min(lengths):,} | máximo {max(lengths):,}")
    for label, key in (("projetos sem nenhum texto", "sem_texto"),
                       ("codigoprojeto diferente do nome da entrada", "codigo_diferente_do_nome")):
        if document_stats[key]:
            print(f"  {label}: {document_stats[key]:,}")

    print(f"\nperguntas: {len(queries):,} (todas ficam no denominador; as não recuperadas contam como erro)")
    checks = (
        ("pergunta vazia depois da preparação", "pergunta_vazia"),
        ("pergunta sem nenhum termo no índice de projetos", "pergunta_sem_termo_no_indice_de_projetos"),
        ("pergunta sem nenhum termo no índice de passagens", "pergunta_sem_termo_no_indice_de_passagens"),
        ("projeto ausente do corpus completo", "projeto_ausente"),
        ("projeto certo com nota 0 (nenhuma palavra em comum)", "projeto_nota_zero"),
        ("passagem ausente do arquivo de passagens", "passagem_ausente"),
        ("passagem só em outros projetos (falha na contagem estrita)", "passagem_so_em_outros_projetos"),
        ("passagem certa com nota 0 (nenhuma palavra em comum)", "passagem_nota_zero"),
    )
    for label, key in checks:
        print(f"  {label}: {why[key]:,}")
    print(f"  passagem certa com cópias: {why['copias_so_no_mesmo_projeto']:,} só no mesmo projeto | "
          f"{why['copias_em_outros_projetos']:,} também em outros projetos")
    if not queries:
        sys.exit("Nenhuma pergunta.")

    report("Projeto certo (Hit@k = Recall@k: uma fonte por pergunta)", project_ranks)
    report("Passagem certa, qualquer cópia do texto conta", passage_ranks)
    report("Passagem certa, só cópias do próprio projeto contam", strict_ranks)
    differ = sum(a != b for a, b in zip(passage_ranks, strict_ranks))
    print(f"  perguntas em que a regra das cópias muda a posição: {differ:,}")

    without = [i for i, other in enumerate(has_other_copies) if not other]
    print(f"\n=== Sem as perguntas cuja passagem tem cópias em outros projetos ({len(without):,} perguntas) ===")
    report("Projeto certo", [project_ranks[i] for i in without])
    report("Passagem certa (aqui as duas regras de cópia coincidem)", [passage_ranks[i] for i in without])

    def outside(ranks: list[int | None]) -> int:
        return sum(r is None or r > FAILURE_CUTOFF for r in ranks)

    print(f"\nnão recuperadas ou fora do top {FAILURE_CUTOFF}: projeto {outside(project_ranks):,} | "
          f"passagem {outside(passage_ranks):,} | passagem estrita {outside(strict_ranks):,}")


if __name__ == "__main__":
    main()
