#!/usr/bin/env python3
"""Reduz o corpus original ao que a seleção de passagens usa.

Etapa 1 do README. Em cada projeto: dos metadados, fica só codigoprojeto; chunks_sem sai; de
chunks_est, sai só palavrachave. Os campos de título ficam e são pulados por select_passages.py.

Entrada: {"<chave do projeto>": {"metadados", "chunks_est", "chunks_sem"}}.
Saída: as mesmas chaves, com {"metadados": {"codigoprojeto"}, "chunks_est"}.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# chunks_est fields to remove.
REMOVED_FIELDS = {"palavrachave"}


def clean_project(project: dict, removed: Counter) -> dict:
    kept_fields = {}
    for key, value in project["chunks_est"].items():
        if key in REMOVED_FIELDS:
            removed[key] += 1
        else:
            kept_fields[key] = value
    return {
        "metadados": {"codigoprojeto": project["metadados"]["codigoprojeto"]},
        "chunks_est": kept_fields,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path)
    args = parser.parse_args()

    with args.corpus_json.open(encoding="utf-8") as file:
        projects = json.load(file)
    if not isinstance(projects, dict):
        sys.exit("The JSON root must be a dictionary of projects.")

    removed: Counter = Counter()
    cleaned = {name: clean_project(project, removed) for name, project in projects.items()}

    json.dump(cleaned, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")

    print(f"Projects: {len(cleaned)}", file=sys.stderr)
    print(f"Removed chunks_est fields: {sum(removed.values())}", file=sys.stderr)
    for field_name, count in sorted(removed.items()):
        print(f"  {field_name}: {count}", file=sys.stderr)


if __name__ == "__main__":
    main()
