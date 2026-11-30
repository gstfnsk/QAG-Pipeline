#!/usr/bin/env python3
"""Cross the dense retrieval ranks with the human annotation, side by side with BM25.

Same analysis as cross_bm25_annotation.py, for the dense retrieval
(dense_retrieval.py --por-pergunta): for the annotated questions, groups them by
the human labels (accepted × not accepted in the strict sense; and, per
criterion, sim × not sim) and shows, for each group, how well the question
retrieved its passage (any copy of the text counts) and its passage in the
strict sense (only copies from its own project count). The dense retrieval has
no project level.

Both query prompts of the dense run are shown: "busca" (task: search result,
the main one) and "qa" (task: question answering). With --bm25, the BM25 ranks
of the same questions are shown in the same table, for comparison.

Checks before any metric (the script stops if one fails): unique ids and unique
(project, position) in the sample; same question text in the sample and in the
human file; every criterion labeled sim, parcialmente or nao; exactly one record
per question in each ranks file; the hash of the question text matches the
sample; every rank is a positive integer or null.

A hit means retrieving the question's own source passage (or a copy of its
text). Another passage that also answers the question counts as a miss in this
protocol.

With --bm25, a paired table shows, for the same questions, which method found
the passage in the top 10: both, only the dense retrieval (busca), only BM25, or
neither.

Inputs: the annotation sample and an annotator's answer file (formats in the
README, "Formato da anotação humana"), and the per-question ranks written by
dense_retrieval.py --por-pergunta (and, optionally, bm25_retrieval.py --por-pergunta).

Usage:
    python cross_dense_annotation.py anotacao/amostra_anotacao.json \
        anotacao/respostas_anotacao_especialista.json dense_per_question.jsonl \
        --bm25 bm25_per_question.jsonl > dense_x_annotation.txt

Prints only numbers and ids. The results are descriptive and very uncertain
because of the size of the groups. Input files are only read.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

from bm25_retrieval import question_hash
from compare_annotations import CRITERIA, LEVELS
from compare_judge import load_human

CUTOFFS = (1, 10)
DENSE_LEVELS = (
    ("densa_rank_passagem_busca", "densa (busca), qualquer cópia"),
    ("densa_rank_passagem_mesmo_projeto_busca", "densa (busca), próprio projeto"),
    ("densa_rank_passagem_qa", "densa (qa), qualquer cópia"),
    ("densa_rank_passagem_mesmo_projeto_qa", "densa (qa), próprio projeto"),
)
BM25_LEVELS = (
    ("bm25_rank_passagem", "BM25, qualquer cópia"),
    ("bm25_rank_passagem_mesmo_projeto", "BM25, próprio projeto"),
)


def load_ranks(path: Path, label: str) -> dict[tuple[str, int], dict]:
    records: dict[tuple[str, int], dict] = {}
    repeated: Counter = Counter()
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key = (record["projeto"], record["indice"])
            if key in records:
                repeated[key] += 1
            records[key] = record
    if repeated:
        sys.exit(f"Chaves (projeto, indice) repetidas no arquivo {label}: {len(repeated)}.")
    if any("hash_pergunta" not in r for r in records.values()):
        sys.exit(f"O arquivo {label} não tem hash_pergunta.")
    return records


def valid_rank(value: object) -> bool:
    """Positive integer (not a boolean) or None."""
    return value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)


def in_top(value: int | None, k: int = 10) -> bool:
    return value is not None and value <= k


def paired(label: str, rows: list[dict], dense_key: str, bm25_key: str) -> None:
    both = sum(in_top(r[dense_key]) and in_top(r[bm25_key]) for r in rows)
    only_dense = sum(in_top(r[dense_key]) and not in_top(r[bm25_key]) for r in rows)
    only_bm25 = sum(in_top(r[bm25_key]) and not in_top(r[dense_key]) for r in rows)
    neither = len(rows) - both - only_dense - only_bm25
    print(f"  {label} (n = {len(rows)})")
    if rows:
        print(f"    ambos {count(both, len(rows))} | só a densa {count(only_dense, len(rows))} | "
              f"só o BM25 {count(only_bm25, len(rows))} | nenhum {count(neither, len(rows))}")


def count(hits: int, n: int) -> str:
    return f"{hits}/{n} ({hits / n:.1%})"


def summary(label: str, rows: list[dict], levels: tuple) -> None:
    print(f"  {label} (n = {len(rows)})")
    if not rows:
        return
    for key, name in levels:
        values = [r[key] if r[key] is not None else math.inf for r in rows]  # null = not retrieved
        hits = " | ".join(f"Hit@{k} {count(sum(v <= k for v in values), len(values))}" for k in CUTOFFS)
        mrr = sum(1 / v for v in values if v <= 10) / len(values)
        median = statistics.median(values)
        median_text = "não recuperada" if median == math.inf else f"{median:g}"
        print(f"    {name:<32} {hits} | MRR@10 {mrr:.2f} | mediana {median_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("amostra", type=Path, help="amostra_anotacao.json (id -> projeto, indice, pergunta).")
    parser.add_argument("humano", type=Path, help="Respostas de um anotador, ou a referência de comparar_anotacoes.html.")
    parser.add_argument("densa", type=Path, help="Saída --por-pergunta do dense_retrieval.py.")
    parser.add_argument("--bm25", type=Path, help="Saída --por-pergunta do bm25_retrieval.py, para comparar.")
    args = parser.parse_args()

    with args.amostra.open(encoding="utf-8") as file:
        items = json.load(file)["itens"]
    repeated_ids = [i for i, n in Counter(item["id"] for item in items).items() if n > 1]
    repeated_keys = [k for k, n in Counter((item["projeto"], item["indice"]) for item in items).items() if n > 1]
    if repeated_ids or repeated_keys:
        sys.exit(f"Amostra com ids repetidos ({len(repeated_ids)}) ou (projeto, indice) repetidos ({len(repeated_keys)}).")
    sample = {item["id"]: item for item in items}
    name, scope, labels = load_human(args.humano)
    files = {"da busca densa": ("densa_", load_ranks(args.densa, "da busca densa"))}
    if args.bm25:
        files["do BM25"] = ("bm25_", load_ranks(args.bm25, "do BM25"))
    levels = DENSE_LEVELS + (BM25_LEVELS if args.bm25 else ())

    problems = []
    rows = []
    for question_id in sorted(labels):
        item = sample.get(question_id)
        if item is None:
            problems.append(f"{question_id}: não está na amostra")
            continue
        if labels[question_id].get("pergunta") not in (None, item["pergunta"]):
            problems.append(f"{question_id}: texto diferente entre a amostra e o arquivo humano")
            continue
        invalid = [c for c in CRITERIA if labels[question_id].get(c) not in LEVELS]
        if invalid:
            problems.append(f"{question_id}: marcação ausente ou fora da escala ({', '.join(LEVELS)}) em {', '.join(invalid)}")
            continue
        row = {"id": question_id, **{c: labels[question_id][c] for c in CRITERIA}}
        for label, (prefix, records) in files.items():
            record = records.get((item["projeto"], item["indice"]))
            if record is None:
                problems.append(f"{question_id}: sem registro no arquivo {label}")
            elif record["hash_pergunta"] != question_hash(item["pergunta"]):
                problems.append(f"{question_id}: o registro {label} é de outra pergunta (hash diferente)")
            else:
                row.update({prefix + key: value for key, value in record.items() if key.startswith("rank_")})
        rows.append(row)
    if problems:
        sys.exit("Cruzamento interrompido, nenhuma métrica calculada:\n  " + "\n  ".join(problems))
    missing = [key for key, _ in levels if any(key not in r for r in rows)]
    if missing:
        sys.exit(f"Campos ausentes nos arquivos de ranks: {', '.join(missing)}")
    bad_ranks = sorted({r["id"] for r in rows for key, _ in levels if not valid_rank(r[key])})
    if bad_ranks:
        sys.exit(f"Ranks inválidos (precisam ser inteiro positivo ou null): {', '.join(bad_ranks)}")

    systems = "busca densa e BM25" if args.bm25 else "busca densa"
    print(f"Humano: {name} ({args.humano.name}) | {len(labels)} {scope} | todas cruzadas com {systems} "
          "e conferidas pelo hash")
    print("Hit@k: perguntas com a passagem de origem entre as k primeiras. Não recuperada conta como erro.\n"
          "Acerto = recuperar a passagem de origem (ou uma cópia do texto); outra passagem que também\n"
          "responda conta como erro neste protocolo.\n"
          "densa (busca) = prompt \"task: search result\" (o principal); densa (qa) = \"task: question answering\".")
    print("Resultados descritivos, com incerteza elevada devido ao tamanho dos grupos. Uma pergunta pode falhar\n"
          "em vários critérios: a diferença entre grupos de um critério não se deve só a esse critério.")

    print("\n=== Todas ===")
    summary("todas", rows, levels)
    print("\n=== Aceitável estrito (sim nos 4) ===")
    accepted = [r for r in rows if all(r[c] == "sim" for c in CRITERIA)]
    not_accepted = [r for r in rows if r not in accepted]
    summary("aceitas (critério estrito)", accepted, levels)
    summary("não aceitas (critério estrito)", not_accepted, levels)
    for criterion in CRITERIA:
        print(f"\n=== {criterion} ===")
        summary("sim", [r for r in rows if r[criterion] == "sim"], levels)
        summary("parcialmente ou não", [r for r in rows if r[criterion] != "sim"], levels)

    if args.bm25:
        print("\n=== Comparação pareada no Hit@10: densa (busca) × BM25, nas mesmas perguntas ===")
        for (dense_key, _), (bm25_key, copy_label) in zip(DENSE_LEVELS[:2], BM25_LEVELS):
            print(f" {copy_label.removeprefix('BM25, ')}")
            paired("todas", rows, dense_key, bm25_key)
            paired("aceitas (critério estrito)", accepted, dense_key, bm25_key)
            paired("não aceitas (critério estrito)", not_accepted, dense_key, bm25_key)

    main_key = DENSE_LEVELS[0][0]
    print("\n=== Perguntas com a passagem fora do top 10 na densa (busca, qualquer cópia) ===")
    for r in rows:
        if r[main_key] is None or r[main_key] > 10:
            shown = " | ".join(f"{label} {'não recuperada' if r[key] is None else r[key]}" for key, label in levels)
            not_sim = [c for c in CRITERIA if r[c] != "sim"]
            print(f"  {r['id']}: {shown} | critérios sem sim: {', '.join(not_sim) or 'nenhum'}")


if __name__ == "__main__":
    main()
