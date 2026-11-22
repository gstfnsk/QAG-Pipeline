#!/usr/bin/env python3
"""Agreement between two human annotators, and acceptance rates of the first.

Inputs are the annotators' answer files (format in the README, "Formato da
anotação humana"): each criterion is "sim", "parcialmente" or "nao".

Usage:
    python compare_annotations.py anotacao/respostas_anotacao_autora.json \
        anotacao/respostas_anotacao_especialista.json > agreement.txt

Prints only numbers and question ids (A001...), never question text, so the
output can be shared. Per criterion, on the questions both annotated:
- exact agreement;
- Cohen's kappa with linear weights (the scale is ordinal: nao < parcialmente < sim);
- Krippendorff's alpha, ordinal;
- Cohen's kappa after collapsing to sim × not sim;
- Gwet's AC1 on sim × not sim (Gwet, 2008), which is less affected than kappa
  when almost everything is "sim" (the kappa paradox, Feinstein & Cicchetti, 1990);
with 95% bootstrap intervals (2,000 resamples, seed 42). Also: the acceptance
rates of each annotator (strict: sim in all 4; with reservations: no "nao"),
with Wilson 95% intervals, and the list of disagreements by id.
Input files are only read, never changed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

CRITERIA = ["clara", "correta", "especifica", "natural"]
LEVELS = ["nao", "parcialmente", "sim"]  # ordinal order
RANK = {level: rank for rank, level in enumerate(LEVELS)}
BOOTSTRAP = 2000


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    answers = {a["id"]: a for a in data["respostas"]}
    incomplete = [i for i, a in answers.items() if any(a.get(c) not in RANK for c in CRITERIA)]
    if incomplete:
        sys.exit(f"{path.name}: {len(incomplete)} pergunta(s) sem todos os critérios marcados: {', '.join(sorted(incomplete)[:10])}")
    return {"anotador": data.get("anotador", path.stem), "respostas": answers}


def weighted_kappa(a: list[int], b: list[int], k: int = 3) -> float | None:
    """Cohen's kappa with linear weights for ordinal ranks 0..k-1."""
    n = len(a)
    weight = [[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)]
    observed = sum(weight[x][y] for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    expected = sum(weight[i][j] * pa[i] / n * pb[j] / n for i in range(k) for j in range(k))
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    expected = sum(pa[c] / n * pb[c] / n for c in set(a) | set(b))
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def gwet_ac1(a: list, b: list, categories=(True, False)) -> float | None:
    """Gwet's AC1 for two raters: chance agreement from the mean prevalence of each category."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    mean = {c: (pa[c] + pb[c]) / (2 * n) for c in categories}
    expected = sum(p * (1 - p) for p in mean.values()) / (len(categories) - 1)
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def krippendorff_ordinal(a: list[int], b: list[int], k: int = 3) -> float | None:
    """Krippendorff's alpha, ordinal metric, two coders, no missing values."""
    coincidence = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        coincidence[x][y] += 1
        coincidence[y][x] += 1
    totals = [sum(row) for row in coincidence]
    n = sum(totals)

    def delta(c: int, d: int) -> float:
        low, high = min(c, d), max(c, d)
        return (sum(totals[low:high + 1]) - (totals[low] + totals[high]) / 2) ** 2

    observed = sum(coincidence[c][d] * delta(c, d) for c in range(k) for d in range(k))
    expected = sum(totals[c] * totals[d] * delta(c, d) for c in range(k) for d in range(k)) / (n - 1)
    return None if expected == 0 else 1 - observed / expected


def bootstrap(metric, a: list, b: list) -> tuple[float, float] | None:
    rng = random.Random(42)
    values = []
    indexes = range(len(a))
    for _ in range(BOOTSTRAP):
        sample = [rng.choice(indexes) for _ in indexes]
        value = metric([a[i] for i in sample], [b[i] for i in sample])
        if value is not None:
            values.append(value)
    if len(values) < BOOTSTRAP / 2:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def wilson(successes: int, n: int) -> tuple[float, float]:
    z = 1.96
    center = (successes + z * z / 2) / (n + z * z)
    half = z * math.sqrt(successes * (n - successes) / n + z * z / 4) / (n + z * z)
    return center - half, center + half


def fmt(value: float | None, interval: tuple[float, float] | None = None) -> str:
    if value is None:
        return "indefinido (todos marcaram igual)"
    text = f"{value:.2f}"
    return text + (f" [{interval[0]:.2f}; {interval[1]:.2f}]" if interval else "")


def acceptance(name: str, answers: dict) -> None:
    n = len(answers)
    strict = sum(all(a[c] == "sim" for c in CRITERIA) for a in answers.values())
    lenient = sum(all(a[c] != "nao" for c in CRITERIA) for a in answers.values())
    print(f"\n{name} ({n} perguntas)")
    for label, count in (("aceitável estrito (sim nos 4)", strict), ("aceitável com ressalvas (nenhum não)", lenient)):
        low, high = wilson(count, n)
        print(f"  {label}: {count}/{n} = {count / n:.1%} [IC 95%: {low:.1%}; {high:.1%}]")
    for criterion in CRITERIA:
        counts = Counter(a[criterion] for a in answers.values())
        print(f"  {criterion:<10} sim {counts['sim']:>3} | parcialmente {counts['parcialmente']:>3} | não {counts['nao']:>3}")
    notes = sum(1 for a in answers.values() if (a.get("observacoes") or "").strip())
    print(f"  perguntas com observação: {notes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("anotacao_a", type=Path, help="Respostas da autora (100 perguntas).")
    parser.add_argument("anotacao_b", type=Path, help="Respostas do especialista (50 perguntas).")
    args = parser.parse_args()

    first, second = load(args.anotacao_a), load(args.anotacao_b)
    a_answers, b_answers = first["respostas"], second["respostas"]
    common = sorted(set(a_answers) & set(b_answers))
    mismatch = [i for i in common if a_answers[i].get("pergunta") != b_answers[i].get("pergunta")]
    if mismatch:
        sys.exit(f"Texto diferente nas mesmas perguntas: {', '.join(mismatch[:10])}. Os arquivos não são da mesma amostra.")

    print("=== Taxas de aceitação ===")
    acceptance(first["anotador"], a_answers)
    acceptance(f"{first['anotador']}, só nas {len(common)} em comum", {i: a_answers[i] for i in common})
    acceptance(second["anotador"], b_answers)

    print(f"\n=== Concordância entre {first['anotador']} e {second['anotador']} ({len(common)} perguntas em comum) ===")
    print("IC 95% por bootstrap entre colchetes.")
    disagreements = []
    for criterion in CRITERIA + ["aceitavel_estrito"]:
        if criterion == "aceitavel_estrito":
            a = ["sim" if all(a_answers[i][c] == "sim" for c in CRITERIA) else "nao" for i in common]
            b = ["sim" if all(b_answers[i][c] == "sim" for c in CRITERIA) else "nao" for i in common]
        else:
            a = [a_answers[i][criterion] for i in common]
            b = [b_answers[i][criterion] for i in common]
        exact = sum(x == y for x, y in zip(a, b)) / len(common)
        ra, rb = [RANK[x] for x in a], [RANK[y] for y in b]
        print(f"\n{criterion}")
        print(f"  concordância exata: {exact:.1%}")
        if criterion != "aceitavel_estrito":
            print(f"  kappa ponderado (linear): {fmt(weighted_kappa(ra, rb), bootstrap(weighted_kappa, ra, rb))}")
            print(f"  alfa de Krippendorff (ordinal): {fmt(krippendorff_ordinal(ra, rb), bootstrap(krippendorff_ordinal, ra, rb))}")
            ca, cb = [x == "sim" for x in a], [y == "sim" for y in b]
            print(f"  kappa sim × não-sim: {fmt(cohen_kappa(ca, cb), bootstrap(cohen_kappa, ca, cb))}")
            print(f"  AC1 de Gwet sim × não-sim: {fmt(gwet_ac1(ca, cb), bootstrap(gwet_ac1, ca, cb))}")
            table = Counter(zip(a, b))
            print("  tabela (linhas: " + first["anotador"] + ", colunas: " + second["anotador"] + ")")
            print("               " + "".join(f"{level:>14}" for level in reversed(LEVELS)))
            for x in reversed(LEVELS):
                print(f"  {x:>12} " + "".join(f"{table[(x, y)]:>14}" for y in reversed(LEVELS)))
            disagreements += [(i, criterion, x, y) for i, x, y in zip(common, a, b) if x != y]
        else:
            print(f"  kappa: {fmt(cohen_kappa(a, b), bootstrap(cohen_kappa, a, b))}")
            ca, cb = [x == "sim" for x in a], [y == "sim" for y in b]
            print(f"  AC1 de Gwet: {fmt(gwet_ac1(ca, cb), bootstrap(gwet_ac1, ca, cb))}")

    print(f"\n=== Divergências ({len(disagreements)}) ===")
    by_id: dict[str, list[str]] = {}
    for question_id, criterion, x, y in disagreements:
        by_id.setdefault(question_id, []).append(f"{criterion} ({first['anotador']}={x}, {second['anotador']}={y})")
    for question_id in sorted(by_id):
        print(f"  {question_id}: " + "; ".join(by_id[question_id]))
    print(f"perguntas com pelo menos uma divergência: {len(by_id)} de {len(common)}")


if __name__ == "__main__":
    main()
