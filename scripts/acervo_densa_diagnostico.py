"""Diagnosis of the dense retrieval over the collection: why the source field is found less often.

Reads the vectors saved by acervo_retrieval.py --densa and the ranks saved with
--por-pergunta (dense and BM25); it does not call Ollama nor embed anything.
Only the "search result" prompt (variant "busca").

1. Checks, to rule out a bug:
   - the field and question vectors belong to the same lists of texts (SHA-256
     of the texts, as in acervo_retrieval.py) and have norm 1; the zero rows are
     exactly the split fields;
   - the strict rank (only fields of the question's own project) is computed
     again here and compared with the one in the dense ranks file.
2. Hit@1 and Hit@10 (any copy counts; ranks from the --por-pergunta files),
   dense and BM25, by group of the source field: split or not (by length
   range), length quartile and field type.
3. When the dense retrieval misses at Hit@1: the type of the field in 1st
   place, whether it is from the same project, and its length.

Source field of a question: the field of its own project that contains the
passage (text_match); if more than one does, the one with the best dense score,
the same that defines the strict rank.

stdout gets only numbers and field names (no corpus text).

Usage:
    python acervo_densa_diagnostico.py corpus.json qa_dataset.json --vetores vectors_embeddinggemma \
        --densa acervo_dense_per_question.jsonl --bm25 acervo_bm25_per_question.jsonl > acervo_dense_diagnosis.txt
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from acervo_retrieval import (QUERY_BLOCK, QUERY_PROMPTS, Fields, dense_rank_of, first, load_per_question, log,
                              sha256, texts_hash)
from verify_passages import text_match

VARIANT = "busca"
UNIT_TOLERANCE = 1e-3
LENGTH_BINS = (5_000, 10_000, 20_000, 50_000)  # characters; 2048 tokens are roughly 6 to 9 thousand characters
TOP_NAMES = 10


# ---------------------------------------------------------------- inputs


def field_names(corpus_path: Path, fields: Fields) -> list[str]:
    """Name of each field, in the order of Fields (same rules), checked text by text."""
    with corpus_path.open(encoding="utf-8") as file:
        corpus = json.load(file)
    entries = []
    for key, project in corpus.items():
        code = first((project.get("metadados") or {}).get("codigoprojeto")) or key.removesuffix(".json")
        entries.append((code, project))
    del corpus
    names: list[str] = []
    for code, project in sorted(entries, key=lambda e: e[0]):
        for name, value in (project.get("chunks_est") or {}).items():
            if isinstance(value, list):
                value = "\n".join(str(v) for v in value if isinstance(v, str))
            if not isinstance(value, str) or not value.strip():
                continue
            i = len(names)
            if i >= len(fields.texts) or fields.texts[i] != value or fields.owner[i] != code:
                sys.exit(f"Os nomes dos campos não batem com a ordem do acervo_retrieval.py (campo {i}).")
            names.append(name)
    if len(names) != len(fields.texts):
        sys.exit(f"Nomes de campo ({len(names):,}) e campos ({len(fields.texts):,}) em número diferente.")
    return names


def read_meta(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Não encontrado: {path}")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def checked_store(meta: dict, path: Path, texts: list[str]) -> None:
    if meta.get("textos") != len(texts) or meta.get("sha256_textos") != texts_hash(texts):
        sys.exit(f"{path.name} não é da mesma lista de textos (número ou SHA-256 diferente).")
    if meta.get("feitos") != len(texts):
        sys.exit(f"{path.name} está incompleto: {meta.get('feitos'):,} de {len(texts):,}.")


def load_field_vectors(folder: Path, distinct: list[str]) -> tuple[np.ndarray, dict, np.ndarray | None, dict]:
    meta = read_meta(folder / "campos_acervo.json")
    checked_store(meta, folder / "campos_acervo.json", distinct)
    vectors = np.array(np.load(folder / "campos_acervo.npy", mmap_mode="r"), dtype=np.float32)
    divided = {int(i): tuple(v) for i, v in meta["divididas"].items()}
    sub = None
    if meta["partes"]:
        parts_dir = folder / "campos_acervo_subtrechos"
        sub = np.vstack([np.load(parts_dir / f"{i:06d}.npy") for i in range(meta["partes"])])
        if len(sub) != meta["subtrechos"]:
            sys.exit(f"Subtrechos salvos ({len(sub):,}) não batem com os metadados ({meta['subtrechos']:,}).")
    return vectors, divided, sub, meta


# ---------------------------------------------------------------- reports


def hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def row(label: str, members: list[int], dense: list, bm25: list) -> str:
    n = len(members)
    if not n:
        return f"  {label}: 0"
    cells = []
    for ranks in (dense, bm25):
        for k in (1, 10):
            cells.append(f"{sum(hit(ranks[i], k) for i in members) / n:6.1%}")
    return f"  {label}: n = {n:,} | densa Hit@1 {cells[0]} Hit@10 {cells[1]} | BM25 Hit@1 {cells[2]} Hit@10 {cells[3]}"


def length_label(i: int) -> str:
    low = 0 if i == 0 else LENGTH_BINS[i - 1] + 1
    return f"{low:,}–{LENGTH_BINS[i]:,}" if i < len(LENGTH_BINS) else f"> {LENGTH_BINS[-1]:,}"


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="O mesmo corpus da rodada do acervo_retrieval.py.")
    parser.add_argument("dataset_json", type=Path, help="O mesmo dataset oficial.")
    parser.add_argument("--vetores", type=Path, required=True, help="Pasta dos vetores da rodada densa.")
    parser.add_argument("--densa", type=Path, required=True, help="Saída --por-pergunta da rodada densa.")
    parser.add_argument("--bm25", type=Path, required=True, help="Saída --por-pergunta da rodada BM25.")
    parser.add_argument("--limite", type=int, help="Usa só as N primeiras perguntas (teste).")
    args = parser.parse_args()

    log("Carregando os campos do acervo...")
    fields = Fields(args.corpus_json)
    names = field_names(args.corpus_json, fields)
    lengths = [len(t) for t in fields.texts]
    distinct: list[str] = []
    distinct_index: dict[str, int] = {}
    field_distinct = []
    for text in fields.texts:
        if text not in distinct_index:
            distinct_index[text] = len(distinct)
            distinct.append(text)
        field_distinct.append(distinct_index[text])
    field_distinct_array = np.asarray(field_distinct, dtype=np.int64)
    del distinct_index

    log("Carregando os vetores dos campos...")
    field_vectors, divided, sub_vectors, field_meta = load_field_vectors(args.vetores, distinct)
    del distinct

    with args.dataset_json.open(encoding="utf-8") as file:
        dataset: dict[str, list[dict]] = json.load(file)
    queries = [(project, position, q) for project, questions in dataset.items() for position, q in enumerate(questions)]
    question_texts = [q["pergunta"] for _, _, q in queries]  # all questions: the stores were made with all of them
    questions_sha = texts_hash(question_texts)
    qname = f"perguntas_{VARIANT}_{questions_sha[:8]}"
    question_meta = read_meta(args.vetores / f"{qname}.json")
    checked_store(question_meta, args.vetores / f"{qname}.json", question_texts)
    query_vectors = np.array(np.load(args.vetores / f"{qname}.npy", mmap_mode="r"), dtype=np.float32)
    if args.limite:
        queries = queries[: args.limite]

    dense_old = load_per_question(args.densa, queries)
    bm25_old = load_per_question(args.bm25, queries)
    if dense_old is None or bm25_old is None:
        sys.exit("As posições salvas não correspondem às perguntas (ver acima).")
    for path, records, key in ((args.densa, dense_old, f"rank_campo_{VARIANT}"), (args.bm25, bm25_old, "rank_campo")):
        if key not in records[0]:
            sys.exit(f"{path.name} não tem {key}: confira se é a saída do sistema certo.")
    dense_rank = [r[f"rank_campo_{VARIANT}"] for r in dense_old]
    dense_strict_saved = [r[f"rank_campo_mesmo_projeto_{VARIANT}"] for r in dense_old]
    bm25_rank = [r["rank_campo"] for r in bm25_old]

    log("Achando o campo certo de cada pergunta (só no próprio projeto)...")
    own_lists = []
    for project, _, question in queries:
        start, end = fields.project_range.get(project, (0, 0))
        own_lists.append([d for d in range(start, end) if text_match(question["passagem"], fields.texts[d])
                          != "nao_encontrada"])

    log("Calculando as notas...")
    divided_rows = np.asarray(sorted(divided, key=lambda i: divided[i][0]), dtype=np.int64)
    sub_starts = np.asarray([divided[i][0] for i in divided_rows], dtype=np.int64)
    correct, top, strict = [], [], []
    for start in range(0, len(queries), QUERY_BLOCK):
        batch = query_vectors[start:min(start + QUERY_BLOCK, len(queries))]
        block = batch @ field_vectors.T
        if sub_vectors is not None:  # the same rule as acervo_retrieval.py: a split field scores its best piece
            block[:, divided_rows] = np.maximum.reduceat(batch @ sub_vectors.T, sub_starts, axis=1)
        for offset, distinct_scores in enumerate(block):
            i = start + offset
            scores = distinct_scores[field_distinct_array]
            own = own_lists[i]
            strict.append(dense_rank_of(scores, own))
            correct.append(max(own, key=lambda d: (scores[d], -d)) if own else None)
            top.append(int(np.argmax(scores)))  # first of the ties, as in rank_of
        if (start // QUERY_BLOCK) % 100 == 0:
            log(f"  {min(start + QUERY_BLOCK, len(queries)):,} de {len(queries):,} perguntas")

    # ------------------------------------------------------------ stdout: only numbers and field names
    n = len(queries)
    print("=== Diagnóstico da busca densa no acervo original (instrução \"search result\") ===")
    print(f"Python {platform.python_version()} | NumPy {np.__version__}")
    for path in (args.corpus_json, args.dataset_json, args.densa, args.bm25):
        print(f"SHA-256 {path.name}: {sha256(path)}")
    print(f"modelo dos campos: {field_meta.get('modelo')} | digest {field_meta.get('digest')}")
    print(f"modelo das perguntas: {question_meta.get('modelo')} | digest {question_meta.get('digest')} | "
          f"instrução \"{QUERY_PROMPTS[VARIANT].strip()}\"")
    print(f"perguntas: {n:,} | campos: {len(fields.texts):,} | textos distintos: {len(field_vectors):,}")

    print("\n--- 1. Conferências ---")
    norms = np.linalg.norm(field_vectors, axis=1)
    zero = set(np.flatnonzero(norms == 0).tolist())
    print(f"  vetores dos campos com norma 1: {int(np.sum(np.abs(norms - 1) < UNIT_TOLERANCE)):,} | "
          f"zerados: {len(zero):,} | outros: {int(np.sum((norms != 0) & (np.abs(norms - 1) >= UNIT_TOLERANCE))):,}")
    print(f"  campos divididos: {len(divided):,} | zerados que não são divididos: {len(zero - set(divided)):,} | "
          f"divididos que não estão zerados: {len(set(divided) - zero):,}")
    if sub_vectors is not None:
        sub_norms = np.linalg.norm(sub_vectors, axis=1)
        print(f"  pedaços: {len(sub_vectors):,} | com norma 1: {int(np.sum(np.abs(sub_norms - 1) < UNIT_TOLERANCE)):,} | "
              f"soma dos pedaços nos metadados: {sum(c for _, c in divided.values()):,}")
    q_norms = np.linalg.norm(query_vectors, axis=1)
    print(f"  vetores das perguntas com norma 1: {int(np.sum(np.abs(q_norms - 1) < UNIT_TOLERANCE)):,} de "
          f"{len(query_vectors):,}")
    print(f"  pergunta sem campo certo no próprio projeto: {sum(c is None for c in correct):,}")
    same = sum(a == b for a, b in zip(strict, dense_strict_saved))
    print(f"  posição estrita recalculada igual à salva: {same:,} de {n:,} (diferentes: {n - same:,})")

    members = [i for i in range(n) if correct[i] is not None]
    is_split = {i: field_distinct[correct[i]] in divided for i in members}
    length = {i: lengths[correct[i]] for i in members}

    print("\n--- 2. Por grupo do campo certo (qualquer cópia conta; posições dos arquivos --por-pergunta) ---")
    print(row("todas", members, dense_rank, bm25_rank))

    print("\n  a) Dividido × não dividido, por faixa de tamanho do campo certo (caracteres)")
    split_members = [i for i in members if is_split[i]]
    whole_members = [i for i in members if not is_split[i]]
    print(row("dividido, todos", split_members, dense_rank, bm25_rank))
    print(row("não dividido, todos", whole_members, dense_rank, bm25_rank))
    if split_members and whole_members:
        print(f"  tamanho mediano do campo certo: dividido {statistics.median(length[i] for i in split_members):,.0f} | "
              f"não dividido {statistics.median(length[i] for i in whole_members):,.0f}")
    bins = {i: int(np.searchsorted(LENGTH_BINS, length[i], side="left")) for i in members}
    for b in range(len(LENGTH_BINS) + 1):
        label = length_label(b)
        print(row(f"{label}, dividido", [i for i in split_members if bins[i] == b], dense_rank, bm25_rank))
        print(row(f"{label}, não dividido", [i for i in whole_members if bins[i] == b], dense_rank, bm25_rank))

    print("\n  b) Quartis do tamanho do campo certo (caracteres)")
    if members:
        edges = np.percentile([length[i] for i in members], [25, 50, 75])
        quartile = {i: int(np.searchsorted(edges, length[i], side="left")) for i in members}  # Q1 = up to edges[0]
        for q in range(4):
            label = f"Q{q + 1} (≤ {edges[q]:,.0f})" if q < 3 else f"Q4 (> {edges[2]:,.0f})"
            print(row(label, [i for i in members if quartile[i] == q], dense_rank, bm25_rank))

    print("\n  c) Tipo do campo certo")
    by_name = Counter(names[correct[i]] for i in members)
    for name, _ in by_name.most_common():
        print(row(name, [i for i in members if names[correct[i]] == name], dense_rank, bm25_rank))

    print("\n--- 3. Campo em 1º lugar quando a densa erra no Hit@1 (qualquer cópia) ---")
    misses = [i for i in members if not hit(dense_rank[i], 1)]
    print(f"  perguntas: {len(misses):,}")
    if misses:
        same_project = sum(fields.owner[top[i]] == queries[i][0] for i in misses)
        print(f"  1º lugar no mesmo projeto: {same_project:,} ({same_project / len(misses):.1%}) | "
              f"em outro projeto: {len(misses) - same_project:,} ({1 - same_project / len(misses):.1%})")
        print(f"  tamanho mediano (caracteres): campo em 1º lugar {statistics.median(lengths[top[i]] for i in misses):,.0f} | "
              f"campo certo {statistics.median(length[i] for i in misses):,.0f}")
        shorter = sum(lengths[top[i]] < length[i] for i in misses)
        print(f"  campo em 1º lugar mais curto que o certo: {shorter:,} ({shorter / len(misses):.1%})")
        top_names = Counter(names[top[i]] for i in misses)
        print("  tipo do campo em 1º lugar:")
        for name, count in top_names.most_common(TOP_NAMES):
            print(f"    {name}: {count:,} ({count / len(misses):.1%})")
        rest = sum(top_names.values()) - sum(c for _, c in top_names.most_common(TOP_NAMES))
        if rest:
            print(f"    outros: {rest:,} ({rest / len(misses):.1%})")
        print("  tipo do campo certo nessas perguntas:")
        miss_correct = Counter(names[correct[i]] for i in misses)
        for name, count in miss_correct.most_common(TOP_NAMES):
            print(f"    {name}: {count:,} ({count / len(misses):.1%})")


if __name__ == "__main__":
    main()
