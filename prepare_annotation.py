#!/usr/bin/env python3
"""Draw the questions for human annotation and build one HTML page per annotator.

The sample is drawn once, with a fixed seed: one random question from each of
100 random projects (so no project appears twice). The second annotator (the
domain specialist) gets the first 50 of those 100, so both annotate the same
50 questions. Running again with the same input and seed gives the same sample.

Usage:
    python prepare_annotation.py qa_dataset.json --saida anotacao

Input: {"<project code>": [{"pergunta", "resposta", "passagem"}, ...], ...}.

Writes into --saida (created if missing; existing files are never overwritten):
    amostra_anotacao.json          id -> projeto, indice (position in the project list), pergunta, resposta, passagem
    anotacao_autora.html           page for the first annotator (100 questions)
    anotacao_especialista.html     page for the domain specialist (the first 50)

Each page is a single offline file (annotation_template.html with the questions
embedded). It saves progress in the browser and downloads a JSON with, for each
question, its id and text, the marks (sim / parcialmente / nao for each
criterion) and the optional observations. The input file is only read, never
changed.

The pages contain the questions and passages, so they must not be committed:
the output folder is in .gitignore.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

TEMPLATE = Path(__file__).with_name("annotation_template.html")
PLACEHOLDER = "/*__DATA__*/null"
SET_NAME = "anotacao"
ANNOTATION = 100
SPECIALIST_SHARE = 50


def draw_sample(dataset: dict[str, list[dict]], seed: int) -> list[dict]:
    """One random question per project, from ANNOTATION random projects with questions."""
    with_questions = sorted(project for project, questions in dataset.items() if questions)
    rng = random.Random(seed)
    sample = []
    for project in rng.sample(with_questions, ANNOTATION):
        index = rng.randrange(len(dataset[project]))
        sample.append({"projeto": project, "indice": index, **dataset[project][index]})
    return sample


def build_page(annotator: str, guide: str, items: list[dict]) -> str:
    data = {"anotador": annotator, "conjunto": SET_NAME, "guia_versao": guide, "itens": items}
    # "</" inside the embedded JSON would close the <script> tag.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        sys.exit(f"Marcador {PLACEHOLDER} não encontrado no modelo {TEMPLATE.name}.")
    return template.replace(PLACEHOLDER, payload)


def write_new(path: Path, text: str) -> None:
    if path.exists():
        sys.exit(f"{path} já existe; não vou sobrescrever. Apague ou use outra pasta em --saida.")
    path.write_text(text, encoding="utf-8")
    print(f"criado: {path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_json", type=Path, help="Dataset de perguntas e respostas, agrupado por projeto.")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--guia", default="v2", help="Versão do guia, registrada no arquivo de respostas (padrão: v2).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.dataset_json.open(encoding="utf-8") as file:
        dataset = json.load(file)
    sample = draw_sample(dataset, args.seed)

    width = len(str(len(sample)))
    records = [
        {"id": f"A{number:0{width}d}", "projeto": q["projeto"], "indice": q["indice"],
         "pergunta": q["pergunta"], "resposta": q["resposta"], "passagem": q["passagem"]}
        for number, q in enumerate(sample, start=1)
    ]
    items = [{key: r[key] for key in ("id", "pergunta", "resposta", "passagem")} for r in records]
    specialist_items = items[:SPECIALIST_SHARE]

    args.saida.mkdir(parents=True, exist_ok=True)
    write_new(args.saida / f"amostra_{SET_NAME}.json",
              json.dumps({"seed": args.seed, "conjunto": SET_NAME, "itens": records}, ensure_ascii=False, indent=2) + "\n")
    write_new(args.saida / f"{SET_NAME}_autora.html", build_page("autora", args.guia, items))
    write_new(args.saida / f"{SET_NAME}_especialista.html", build_page("especialista", args.guia, specialist_items))
    print(f"{SET_NAME}: autora {len(items)} perguntas | especialista {len(specialist_items)} perguntas", file=sys.stderr)


if __name__ == "__main__":
    main()
