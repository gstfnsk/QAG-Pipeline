#!/usr/bin/env python3
"""Look for near-duplicate questions inside each project of the final dataset.

During generation (generate_qa.py), a new question is compared only with the
questions already accepted for the same project ("conta"): with a Jaccard
similarity of content stems at or above the threshold, it is discarded.
Questions marked by the checks are never added to that list, so they are never
compared with each other, and a question accepted after them is not compared
with them. Since some kinds of marked questions enter the final dataset
(build_dataset.py), the dataset may contain near-duplicates.

This script compares every pair of questions of the same project, with the
same similarity function and threshold used in the generation
(generate_qa.similarity, DUPLICATE_THRESHOLD), and also reports identical
questions and other ranges for context.

--geracao (optional) takes the outputs of generate_qa.py used to build the
dataset, to tell which pairs involve marked questions (same inclusion rule as
build_dataset.origin). The origin is looked up by question text; two questions
of a project with the same text and different origins are reported as
"ambígua". Pairs of two "conta" questions should not exist, because the
generation prevents them: their count works as a check.

Usage:
    python check_near_duplicates.py qa_dataset.json --geracao qa.json qa_example_projects.json \
        --saida-pares near_duplicate_pairs.txt > near_duplicates.txt

stdout gets only counts, project codes and question positions. --saida-pares
(optional) writes every pair at or above the threshold with both questions and
answers, for reading. Input files are only read.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from build_dataset import origin as inclusion_origin
from generate_qa import DUPLICATE_THRESHOLD, similarity

LIMIT = f"{DUPLICATE_THRESHOLD:.1f}".replace(".", ",")
RANGES = ((1.0, "idênticas em radicais (1,0)"), (0.8, "0,8 a 1,0"), (DUPLICATE_THRESHOLD, f"{LIMIT} a 0,8"),
          (0.4, f"0,4 a {LIMIT}"))


def load_origins(paths: list[Path]) -> dict[tuple[str, str], set[str]]:
    """(project, question text) -> {"conta"} / {"marcada"} for the questions that enter the dataset."""
    origins: dict[tuple[str, str], set[str]] = {}
    for path in paths:
        with path.open(encoding="utf-8") as file:
            run = json.load(file)
        for question in run["perguntas"]:
            source = inclusion_origin(question)
            if source is None:
                continue
            kind = "conta" if source == "conta" else "marcada"
            origins.setdefault((question["projeto"], question["pergunta"]), set()).add(kind)
    return origins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_json", type=Path, help="Dataset final: {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--geracao", type=Path, nargs="+", help="Saídas do generate_qa.py usadas no dataset.")
    parser.add_argument("--saida-pares", type=Path, help="Arquivo com os pares quase iguais (tem texto do corpus).")
    args = parser.parse_args()

    with args.dataset_json.open(encoding="utf-8") as file:
        dataset: dict[str, list[dict]] = json.load(file)
    origin = load_origins(args.geracao) if args.geracao else {}

    def kind(project: str, question: dict) -> str:
        sources = origin.get((project, question["pergunta"]))
        if not sources:
            return "sem origem"
        return next(iter(sources)) if len(sources) == 1 else "ambígua"

    pairs_total = 0
    ranges: Counter = Counter()
    near: list[tuple[float, str, int, int]] = []
    exact_text = 0
    for project, questions in dataset.items():
        for (i, a), (j, b) in combinations(enumerate(questions), 2):
            pairs_total += 1
            if a["pergunta"].strip() == b["pergunta"].strip():
                exact_text += 1
            value = similarity(a["pergunta"], b["pergunta"])
            for low, label in RANGES:
                if value >= low:
                    ranges[label] += 1
                    break
            if value >= DUPLICATE_THRESHOLD:
                near.append((value, project, i, j))

    n_questions = sum(len(qs) for qs in dataset.values())
    print(f"projetos: {len(dataset):,} | perguntas: {n_questions:,} | "
          f"projetos com 2 ou mais perguntas: {sum(len(qs) > 1 for qs in dataset.values()):,}")
    print(f"pares de perguntas do mesmo projeto: {pairs_total:,}")
    print(f"pares com o texto da pergunta idêntico: {exact_text:,}")
    print("pares por faixa de similaridade (Jaccard dos radicais, a mesma medida da geração):")
    for _, label in RANGES:
        print(f"  {label}: {ranges[label]:,}")
    involved = {(p, k) for _, p, i, j in near for k in (i, j)}
    share = f"{len(involved) / n_questions:.2%}".replace(".", ",") if n_questions else "0,00%"
    print(f"\npares quase iguais (similaridade de {LIMIT} ou mais, o limite da geração): {len(near):,}")
    print(f"  perguntas envolvidas: {len(involved):,} ({share} do dataset) | "
          f"projetos: {len({p for _, p, _, _ in near}):,}")
    if args.geracao:
        kinds = Counter(" × ".join(sorted((kind(p, dataset[p][i]), kind(p, dataset[p][j])))) for _, p, i, j in near)
        print("  por origem das duas perguntas (conta × conta não deveria existir):")
        for label, count in kinds.most_common():
            print(f"    {label}: {count:,}")
    if near:
        listed = ", ".join(f"{p} ({i}, {j}; {v:.2f})" for v, p, i, j in sorted(near, reverse=True)[:30])
        print(f"  pares (projeto, posições das perguntas na lista do projeto, similaridade), até 30: {listed}")

    if args.saida_pares:
        with args.saida_pares.open("w", encoding="utf-8") as out:
            for value, project, i, j in sorted(near, reverse=True):
                a, b = dataset[project][i], dataset[project][j]
                out.write(f"=== projeto {project} | perguntas {i} e {j} | similaridade {value:.2f}"
                          + (f" | {kind(project, a)} × {kind(project, b)}" if args.geracao else "") + " ===\n")
                out.write(f"P{i}: {a['pergunta']}\nR{i}: {a['resposta']}\n")
                out.write(f"P{j}: {b['pergunta']}\nR{j}: {b['resposta']}\n")
                out.write("São a mesma pergunta? sim / não\n\n")
        print(f"\npares para leitura: {args.saida_pares.name}")


if __name__ == "__main__":
    main()
