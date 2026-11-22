#!/usr/bin/env python3
"""Build the final QA dataset from one or more outputs of generate_qa.py.

Inclusion rule. A generated question enters the dataset when its only possible
problems are the ones reviewed and accepted:
- conta: evidence found and no warning (the questions that counted during
  generation);
- evidencia_nao_encontrada: evidence not found in the passage, no warning;
- possivel_sim_nao: the only warning is possivel_sim_nao, evidence found;
- possivel_sim_nao_e_evidencia_nao_encontrada: the only warning is
  possivel_sim_nao and the evidence was not found.
Questions with any other warning stay out. There is no limit per project.

More than one run. generate_qa.py leaves out the projects whose passages are
used as few-shot examples. If those projects are generated in a separate run,
pass both outputs: they must use the same configuration (config_hash) and have
no project in common. With --exemplos, questions generated from the very
passage used as a few-shot example are also left out, because the model saw
that passage, and its expected output, in the prompt.

Usage:
    python build_dataset.py qa.json > qa_dataset.json
    python build_dataset.py qa.json qa_example_projects.json --exemplos qa_examples.json > qa_dataset.json

Output (stdout): {"<project code>": [{"pergunta", "resposta", "passagem"}, ...], ...}
with every project of the runs, sorted by code (projects without questions keep
[]), and the questions of each project in generation order. A summary, with the
count per origin and run, goes to stderr. Input files are only read, never changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ACCEPTED_WARNING = "possivel_sim_nao"
FIELDS = ("pergunta", "resposta", "passagem")


def origin(question: dict) -> str | None:
    """Why the question is in the dataset, or None if it stays out."""
    warnings = set(question["avisos"])
    if warnings - {ACCEPTED_WARNING}:
        return None
    evidence_ok = bool(question["evidencia_ok"])
    if not warnings:
        return "conta" if evidence_ok else "evidencia_nao_encontrada"
    return "possivel_sim_nao" if evidence_ok else "possivel_sim_nao_e_evidencia_nao_encontrada"


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("qa_json", type=Path, nargs="+", help="Saídas do generate_qa.py.")
    parser.add_argument("--exemplos", type=Path,
                        help="Exemplos few-shot usados no prompt: as perguntas geradas da própria passagem de um exemplo ficam fora.")
    args = parser.parse_args()

    runs = [(path.name, load(path)) for path in args.qa_json]
    hashes = {run["config"]["config_hash"] for _, run in runs}
    if len(hashes) > 1:
        sys.exit("As rodadas usaram configurações diferentes (config_hash); confira antes de juntar.")
    seen: dict[str, str] = {}
    for name, run in runs:
        for project in run["projetos"]:
            if project["projeto"] in seen:
                sys.exit(f"Projeto {project['projeto']} em duas rodadas ({seen[project['projeto']]} e {name}).")
            seen[project["projeto"]] = name
    example_passages = set()
    if args.exemplos:
        examples = load(args.exemplos)
        example_passages = {(e["projeto"], e["passagem"]) for e in examples["positivos"] + examples["negativos"]}

    dataset: dict[str, list[dict[str, str]]] = {project: [] for project in sorted(seen)}
    counts: Counter = Counter()
    for name, run in runs:
        for question in sorted(run["perguntas"], key=lambda q: q["tentativa"]):
            source = origin(question)
            if source is None:
                counts[(name, "fora: outro aviso")] += 1
                continue
            if source == "conta" and not question["conta"]:
                sys.exit(f"Inconsistência: pergunta sem aviso e com evidência ok, mas conta=false ({question['projeto']}).")
            if (question["projeto"], question["passagem"]) in example_passages:
                counts[(name, "fora: passagem do exemplo few-shot")] += 1
                continue
            dataset[question["projeto"]].append({key: question[key] for key in FIELDS})
            counts[(name, source)] += 1

    total = sum(len(questions) for questions in dataset.values())
    per_project = Counter(len(questions) for questions in dataset.values())
    print(f"Projetos: {len(dataset):,} | perguntas no dataset: {total:,}", file=sys.stderr)
    for (name, label), count in sorted(counts.items()):
        print(f"  {name} | {label}: {count:,}", file=sys.stderr)
    print(f"  perguntas por projeto: {dict(sorted(per_project.items()))}", file=sys.stderr)

    json.dump(dataset, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
