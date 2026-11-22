#!/usr/bin/env python3
"""Cross the BM25 ranks with the human annotation: do rejected questions retrieve worse?

For the annotated questions, groups them by the human labels (accepted × not
accepted in the strict sense; and, per criterion, sim × not sim) and shows, for
each group, how well the question retrieved its project, its passage (any copy
of the text counts) and its passage in the strict sense (only copies from its
own project count).

Inputs:
- the annotation sample (amostra_anotacao.json), which maps each id (A001...) to
  its project, its position in the official dataset and the question text;
- an annotator's answer file (format in the README, "Formato da anotação humana");
- the per-question ranks written by bm25_retrieval.py --por-pergunta, which
  carry a hash of the question text.

Checks before any metric (the script stops if one fails):
- the question text is the same in the sample and in the human file;
- every annotated question has exactly one BM25 record (a missing record is a
  matching problem, not a retrieval miss; a repeated key would overwrite another);
- the hash of the question text in the BM25 record matches the sample, so a
  change in the order of the dataset cannot pair a label with another
  question's rank.
A rank of null is a retrieval miss (the source was not retrieved) and counts
as the worst position.

Usage:
    python cross_bm25_annotation.py anotacao/amostra_anotacao.json \
        anotacao/respostas_anotacao_especialista.json bm25_per_question.jsonl > bm25_x_annotation.txt

Prints only numbers and ids. The results are descriptive and very uncertain
because of the size of the groups. One question can fail several criteria, so a
difference between groups of one criterion is not caused by that criterion
alone. Input files are only read.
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
from compare_annotations import CRITERIA
from compare_judge import load_human

CUTOFFS = (1, 10)
LEVELS = (("rank_projeto", "projeto"), ("rank_passagem", "passagem, qualquer cópia"),
          ("rank_passagem_mesmo_projeto", "passagem, só do próprio projeto"))


def count(hits: int, n: int) -> str:
    return f"{hits}/{n} ({hits / n:.1%})"


def summary(label: str, rows: list[dict]) -> None:
    print(f"  {label} (n = {len(rows)})")
    if not rows:
        return
    for key, name in LEVELS:
        values = [r[key] if r[key] is not None else math.inf for r in rows]  # null = not retrieved
        hits = " | ".join(f"Hit@{k} {count(sum(v <= k for v in values), len(values))}" for k in CUTOFFS)
        mrr = sum(1 / v for v in values if v <= 10) / len(values)
        median = statistics.median(values)
        median_text = "não recuperada" if median == math.inf else f"{median:g}"
        print(f"    {name:<32} {hits} | MRR@10 {mrr:.2f} | mediana {median_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("amostra", type=Path, help="amostra_anotacao.json (id -> projeto, indice, pergunta).")
    parser.add_argument("humano", type=Path, help="Respostas de um anotador.")
    parser.add_argument("bm25", type=Path, help="Saída --por-pergunta do bm25_retrieval.py.")
    args = parser.parse_args()

    with args.amostra.open(encoding="utf-8") as file:
        sample = {item["id"]: item for item in json.load(file)["itens"]}
    name, scope, labels = load_human(args.humano)

    records: dict[tuple[str, int], dict] = {}
    repeated: Counter = Counter()
    with args.bm25.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key = (record["projeto"], record["indice"])
            if key in records:
                repeated[key] += 1
            records[key] = record
    if repeated:
        sys.exit(f"Chaves (projeto, indice) repetidas no arquivo do BM25: {len(repeated)}. Rode o BM25 de novo.")
    if any("hash_pergunta" not in r for r in records.values()):
        sys.exit("O arquivo do BM25 não tem hash_pergunta: rode de novo o bm25_retrieval.py atual.")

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
        record = records.get((item["projeto"], item["indice"]))
        if record is None:
            problems.append(f"{question_id}: sem registro no arquivo do BM25")
            continue
        if record["hash_pergunta"] != question_hash(item["pergunta"]):
            problems.append(f"{question_id}: o registro do BM25 é de outra pergunta (hash diferente)")
            continue
        rows.append({**record, **{c: labels[question_id][c] for c in CRITERIA}, "id": question_id})
    if problems:
        sys.exit("Cruzamento interrompido, nenhuma métrica calculada:\n  " + "\n  ".join(problems))

    print(f"Humano: {name} ({args.humano.name}) | {len(labels)} {scope} | todas cruzadas com o BM25 e conferidas pelo hash")
    print("Hit@k: perguntas com a fonte entre as k primeiras. Não recuperada conta como erro.")
    print("Resultados descritivos, com incerteza elevada devido ao tamanho dos grupos. Uma pergunta pode falhar\n"
          "em vários critérios: a diferença entre grupos de um critério não se deve só a esse critério.")

    print("\n=== Todas ===")
    summary("todas", rows)
    print("\n=== Aceitável estrito (sim nos 4) ===")
    accepted = [r for r in rows if all(r[c] == "sim" for c in CRITERIA)]
    summary("aceitas", accepted)
    summary("não aceitas", [r for r in rows if r not in accepted])
    for criterion in CRITERIA:
        print(f"\n=== {criterion} ===")
        summary("sim", [r for r in rows if r[criterion] == "sim"])
        summary("parcialmente ou não", [r for r in rows if r[criterion] != "sim"])

    print("\n=== Perguntas não recuperadas ou fora do top 10 em algum nível ===")
    for r in rows:
        if any(r[key] is None or r[key] > 10 for key, _ in LEVELS):
            shown = " | ".join(f"{name} {'não recuperada' if r[key] is None else r[key]}" for key, name in LEVELS)
            not_sim = [c for c in CRITERIA if r[c] != "sim"]
            print(f"  {r['id']}: {shown} | critérios sem sim: {', '.join(not_sim) or 'nenhum'}")


if __name__ == "__main__":
    main()
