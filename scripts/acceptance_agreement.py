#!/usr/bin/env python3
"""Agreement on acceptance (strict and flexible) between the expert and the author, and the expert and the judge.

Two binary labels per question, from the four criteria:
- strict acceptable: sim in all four criteria;
- flexible acceptable: no "nao" in any criterion (sim or parcialmente in all).
For each pair (author × expert, judge × expert), on the questions both labeled,
prints the exact agreement (no interval), Cohen's kappa and Gwet's AC1 with 95%
bootstrap intervals, and the 2×2 table. Same functions as compare_annotations.py:
the bootstrap resamples questions (the pair of labels stays together), 2,000
resamples, seed 42, percentile interval; resamples where kappa is undefined
(both raters gave a single category) are skipped, and no interval is shown if
more than half are. AC1 always uses the two categories (accepted, not accepted),
even when one is not observed.
The strict rows repeat what compare_annotations.py and compare_judge.py already
print: they work as a check.

Annotation files: format in the README ("Formato da anotação humana"); the
judge file is the output of judge_qa.py.

Usage:
    python acceptance_agreement.py anotacao/respostas_anotacao_especialista.json \
        --autora anotacao/respostas_anotacao_autora.json \
        --juiz judge_output.json > acceptance_agreement.txt

Prints only numbers. Input files are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from compare_annotations import CRITERIA, LEVELS, bootstrap, cohen_kappa, fmt, gwet_ac1, load

RULES = (
    ("aceitável estrito (sim nos 4)", lambda a: all(a[c] == "sim" for c in CRITERIA)),
    ("aceitável flexível (nenhum não)", lambda a: all(a[c] in ("sim", "parcialmente") for c in CRITERIA)),
)


def load_judge(path: Path) -> dict[str, dict]:
    """Judge items without error. judge_qa.py writes "erro" only on failed items."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    items = data["avaliacoes"]
    repeated = sorted(i for i, n in Counter(a["id"] for a in items).items() if n > 1)
    if repeated:
        sys.exit(f"{path.name}: ids repetidos: {', '.join(repeated[:10])}")
    judged = {a["id"]: a for a in items if "erro" not in a}
    print(f"Juiz: {len(items)} avaliações carregadas, {len(items) - len(judged)} com erro (fora da comparação).")
    invalid = [i for i, a in judged.items() if any(a.get(c) not in LEVELS for c in CRITERIA)]
    if invalid:
        sys.exit(f"{path.name}: marcação fora da escala em {', '.join(sorted(invalid)[:10])}")
    return judged


def compare(name: str, reference: dict[str, dict], other: dict[str, dict], ref_name: str) -> None:
    common = sorted(set(reference) & set(other))
    if not common:
        sys.exit(f"{name} × {ref_name}: nenhuma pergunta em comum.")
    missing = len(set(reference) - set(other))
    mismatch = [i for i in common
                if None not in (reference[i].get("pergunta"), other[i].get("pergunta"))
                and reference[i]["pergunta"] != other[i]["pergunta"]]
    if mismatch:
        sys.exit(f"Texto diferente nas mesmas perguntas ({name}): {', '.join(mismatch[:10])}")
    print(f"\n=== {name} × {ref_name} ({len(common)} perguntas em comum; "
          f"{missing} de {len(reference)} do {ref_name} sem correspondência) ===")
    for label, rule in RULES:
        a = [rule(other[i]) for i in common]
        b = [rule(reference[i]) for i in common]
        exact = sum(x == y for x, y in zip(a, b)) / len(common)
        print(f"\n{label}")
        print(f"  taxa: {name} {sum(a)}/{len(a)} = {sum(a) / len(a):.1%} | {ref_name} {sum(b)}/{len(b)} = {sum(b) / len(b):.1%}")
        print(f"  concordância exata: {exact:.1%}")
        print(f"  kappa: {fmt(cohen_kappa(a, b), bootstrap(cohen_kappa, a, b))}")
        print(f"  AC1 de Gwet: {fmt(gwet_ac1(a, b), bootstrap(gwet_ac1, a, b))}")
        both = sum(x and y for x, y in zip(a, b))
        only_other = sum(x and not y for x, y in zip(a, b))
        only_ref = sum(y and not x for x, y in zip(a, b))
        print(f"  aceitam os dois: {both} | só {name}: {only_other} | só {ref_name}: {only_ref} | "
              f"nenhum: {len(common) - both - only_other - only_ref}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("especialista", type=Path, help="Respostas do especialista (a referência).")
    parser.add_argument("--autora", type=Path, help="Respostas da autora.")
    parser.add_argument("--juiz", type=Path, help="Saída do judge_qa.py.")
    args = parser.parse_args()
    if not (args.autora or args.juiz):
        parser.error("informe --autora, --juiz ou os dois.")

    expert = load(args.especialista)
    print("IC 95% por bootstrap entre colchetes. Referência: " + expert["anotador"] + ".")
    if args.autora:
        author = load(args.autora)
        compare(author["anotador"], expert["respostas"], author["respostas"], expert["anotador"])
    if args.juiz:
        compare("juiz", expert["respostas"], load_judge(args.juiz), expert["anotador"])


if __name__ == "__main__":
    main()
