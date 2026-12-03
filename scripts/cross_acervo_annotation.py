#!/usr/bin/env python3
"""Cross the retrieval ranks (acervo_retrieval.py) with the human annotation, BM25 and dense side by side.

Inputs: the annotation sample and an annotator's answer file (formats in the
README, "Formato da anotação humana"), and the per-question ranks written by
acervo_retrieval.py --por-pergunta, in BM25 mode and in dense mode. The index
unit is the field, and the project score is the score of its best field. For the annotated
questions, groups them by the human labels (accepted × not accepted in the
strict sense; and, per criterion, sim × not sim) and shows, for each group, how
well the question retrieved:
- the field that contains its source passage (any copy of the text counts);
- that field in the strict sense (only fields from its own project count);
- its project.

Both runs are needed: the BM25 run and the dense run (both query prompts of the
dense run are shown: "busca", task: search result, the main one; and "qa", task:
question answering).

Checks before any metric (the script stops if one fails): unique ids and unique
(project, position) in the sample; same question text in the sample and in the
human file; every criterion labeled sim, parcialmente or nao; exactly one record
per question in each ranks file; the hash of the question text matches the
sample; every rank is a positive integer or null.

A paired table shows, for the same questions, which method found the field (and
the project) in the top 10: both, only the dense retrieval (busca), only BM25,
or neither.

Usage:
    python cross_acervo_annotation.py anotacao/amostra_anotacao.json \
        anotacao/respostas_anotacao_especialista.json \
        acervo_bm25_per_question.jsonl acervo_dense_per_question.jsonl > acervo_x_annotation.txt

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

from acervo_retrieval import question_hash
from compare_annotations import CRITERIA, LEVELS
from compare_judge import load_human

CUTOFFS = (1, 10)

BM25_LEVELS = (
    ("bm25_rank_campo", "BM25, campo, qualquer cópia"),
    ("bm25_rank_campo_mesmo_projeto", "BM25, campo, próprio projeto"),
    ("bm25_rank_projeto", "BM25, projeto"),
)
DENSE_LEVELS = (
    ("densa_rank_campo_busca", "densa (busca), campo, qualquer"),
    ("densa_rank_campo_mesmo_projeto_busca", "densa (busca), campo, próprio"),
    ("densa_rank_projeto_busca", "densa (busca), projeto"),
    ("densa_rank_campo_qa", "densa (qa), campo, qualquer"),
    ("densa_rank_campo_mesmo_projeto_qa", "densa (qa), campo, próprio"),
    ("densa_rank_projeto_qa", "densa (qa), projeto"),
)
LEVELS_ALL = BM25_LEVELS + DENSE_LEVELS
# (dense key, BM25 key, label) for the paired comparison, dense = "busca".
PAIRS = (
    ("densa_rank_campo_busca", "bm25_rank_campo", "campo, qualquer cópia"),
    ("densa_rank_campo_mesmo_projeto_busca", "bm25_rank_campo_mesmo_projeto", "campo, próprio projeto"),
    ("densa_rank_projeto_busca", "bm25_rank_projeto", "projeto"),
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


def paired(label: str, rows: list[dict], dense_key: str, bm25_key: str) -> None:
    both = sum(in_top(r[dense_key]) and in_top(r[bm25_key]) for r in rows)
    only_dense = sum(in_top(r[dense_key]) and not in_top(r[bm25_key]) for r in rows)
    only_bm25 = sum(in_top(r[bm25_key]) and not in_top(r[dense_key]) for r in rows)
    neither = len(rows) - both - only_dense - only_bm25
    print(f"  {label} (n = {len(rows)})")
    if rows:
        print(f"    ambos {count(both, len(rows))} | só a densa {count(only_dense, len(rows))} | "
              f"só o BM25 {count(only_bm25, len(rows))} | nenhum {count(neither, len(rows))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("amostra", type=Path, help="amostra_anotacao.json (id -> projeto, indice, pergunta).")
    parser.add_argument("humano", type=Path, help="Respostas de um anotador.")
    parser.add_argument("bm25", type=Path, help="Saída --por-pergunta do acervo_retrieval.py (BM25).")
    parser.add_argument("densa", type=Path, help="Saída --por-pergunta do acervo_retrieval.py --densa.")
    args = parser.parse_args()

    with args.amostra.open(encoding="utf-8") as file:
        items = json.load(file)["itens"]
    repeated_ids = [i for i, n in Counter(item["id"] for item in items).items() if n > 1]
    repeated_keys = [k for k, n in Counter((item["projeto"], item["indice"]) for item in items).items() if n > 1]
    if repeated_ids or repeated_keys:
        sys.exit(f"Amostra com ids repetidos ({len(repeated_ids)}) ou (projeto, indice) repetidos ({len(repeated_keys)}).")
    sample = {item["id"]: item for item in items}
    name, scope, labels = load_human(args.humano)
    files = {
        "do BM25": ("bm25_", load_ranks(args.bm25, "do BM25")),
        "da busca densa": ("densa_", load_ranks(args.densa, "da busca densa")),
    }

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
    missing = [key for key, _ in LEVELS_ALL if any(key not in r for r in rows)]
    if missing:
        sys.exit(f"Campos ausentes nos arquivos de ranks (os arquivos são do acervo_retrieval.py?): {', '.join(missing)}")
    bad_ranks = sorted({r["id"] for r in rows for key, _ in LEVELS_ALL if not valid_rank(r[key])})
    if bad_ranks:
        sys.exit(f"Ranks inválidos (precisam ser inteiro positivo ou null): {', '.join(bad_ranks)}")

    print(f"Humano: {name} ({args.humano.name}) | {len(labels)} {scope} | todas cruzadas com o BM25 e a busca "
          "densa no índice de campos, e conferidas pelo hash")
    print("Hit@k: perguntas com o campo (ou o projeto) de origem entre os k primeiros. Não recuperado conta como erro.\n"
          "Campo de origem = campo que contém a passagem de origem (ou uma cópia do texto); outro campo que também\n"
          "responda conta como erro neste protocolo. Projeto: nota do projeto = nota do seu melhor campo.\n"
          "densa (busca) = prompt \"task: search result\" (o principal); densa (qa) = \"task: question answering\".")
    print("Resultados descritivos, com incerteza elevada devido ao tamanho dos grupos. Uma pergunta pode falhar\n"
          "em vários critérios: a diferença entre grupos de um critério não se deve só a esse critério.")

    print("\n=== Todas ===")
    summary("todas", rows, LEVELS_ALL)
    print("\n=== Aceitável estrito (sim nos 4) ===")
    accepted = [r for r in rows if all(r[c] == "sim" for c in CRITERIA)]
    not_accepted = [r for r in rows if r not in accepted]
    summary("aceitas (critério estrito)", accepted, LEVELS_ALL)
    summary("não aceitas (critério estrito)", not_accepted, LEVELS_ALL)
    for criterion in CRITERIA:
        print(f"\n=== {criterion} ===")
        summary("sim", [r for r in rows if r[criterion] == "sim"], LEVELS_ALL)
        summary("parcialmente ou não", [r for r in rows if r[criterion] != "sim"], LEVELS_ALL)

    print("\n=== Comparação pareada no Hit@10: densa (busca) × BM25, nas mesmas perguntas ===")
    for dense_key, bm25_key, label in PAIRS:
        print(f" {label}")
        paired("todas", rows, dense_key, bm25_key)
        paired("aceitas (critério estrito)", accepted, dense_key, bm25_key)
        paired("não aceitas (critério estrito)", not_accepted, dense_key, bm25_key)

    print("\n=== Perguntas com o campo fora do top 10 no BM25 ou na densa (busca), qualquer cópia ===")
    for r in rows:
        if not in_top(r["bm25_rank_campo"]) or not in_top(r["densa_rank_campo_busca"]):
            shown = " | ".join(f"{label} {'não recuperado' if r[key] is None else r[key]}" for key, label in LEVELS_ALL)
            not_sim = [c for c in CRITERIA if r[c] != "sim"]
            print(f"  {r['id']}: {shown} | critérios sem sim: {', '.join(not_sim) or 'nenhum'}")


if __name__ == "__main__":
    main()
