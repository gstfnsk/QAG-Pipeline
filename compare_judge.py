#!/usr/bin/env python3
"""Agreement between the LLM judge and one human annotation file.

The human file is an annotator's answer file (format in the README, "Formato da
anotação humana"): all its questions are used (the author's 100, or the expert's 50).

Usage:
    python compare_judge.py anotacao/respostas_anotacao_especialista.json judge_qwen3-14b.json > judge_x_expert.txt
    python compare_judge.py anotacao/respostas_anotacao_autora.json judge_qwen3-14b.json > judge_x_author.txt

Prints only numbers and question ids, never question text. Per criterion:
exact agreement, Cohen's kappa with linear weights, Krippendorff's alpha
(ordinal), Cohen's kappa and Gwet's AC1 on sim × not sim, with 95% bootstrap
intervals; the confusion table; and the judge's precision and recall in finding
problems (not sim), taking the human file as the truth. Also the acceptance rates
of the human and of the judge on the same questions. Input files are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from compare_annotations import (CRITERIA, LEVELS, RANK, bootstrap, cohen_kappa, fmt, gwet_ac1,
                                 krippendorff_ordinal, weighted_kappa, wilson)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def rates(name: str, labels: dict[str, dict]) -> None:
    n = len(labels)
    strict = sum(all(a[c] == "sim" for c in CRITERIA) for a in labels.values())
    lenient = sum(all(a[c] != "nao" for c in CRITERIA) for a in labels.values())
    print(f"\n{name} ({n} perguntas)")
    for label, count in (("aceitável estrito (sim nos 4)", strict), ("aceitável com ressalvas (nenhum não)", lenient)):
        low, high = wilson(count, n)
        print(f"  {label}: {count}/{n} = {count / n:.1%} [IC 95%: {low:.1%}; {high:.1%}]")
    for criterion in CRITERIA:
        counts = Counter(a[criterion] for a in labels.values())
        print(f"  {criterion:<10} sim {counts['sim']:>3} | parcialmente {counts['parcialmente']:>3} | não {counts['nao']:>3}")


def ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} = {numerator / denominator:.0%}" if denominator else "indefinido (0 casos)"


def load_human(path: Path) -> tuple[str, str, dict[str, dict]]:
    """(name, scope, {id: labels}) from an annotator's answer file."""
    data = load_json(path)
    answers = data["respostas"]
    name = data.get("anotador", path.stem)
    return name, f"perguntas anotadas por {name}", {a["id"]: a for a in answers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("humano", type=Path, help="Respostas de um anotador.")
    parser.add_argument("juiz", type=Path, help="Saída do judge_qa.py.")
    args = parser.parse_args()

    name, scope, reference = load_human(args.humano)
    pending = [i for i, a in reference.items() if any(a.get(c) not in RANK for c in CRITERIA)]
    if pending:
        sys.exit(f"Arquivo humano com critério pendente: {', '.join(sorted(pending)[:10])}")

    judge_data = load_json(args.juiz)
    judged = {a["id"]: a for a in judge_data["avaliacoes"]}
    errors = sorted(i for i in reference if i in judged and "erro" in judged[i])
    missing = sorted(i for i in reference if i not in judged)
    common = sorted(i for i in reference if i in judged and "erro" not in judged[i])

    config = judge_data.get("config", {})
    print(f"Juiz: {config.get('modelo', '?')} | versão do método {config.get('versao', '?')} | "
          f"config {config.get('config_hash', '?')}")
    print(f"Humano: {name} ({args.humano.name}) | {len(reference)} {scope} | avaliadas pelo juiz sem erro: {len(common)}")
    if errors:
        listed = ", ".join(f"{i} ({judged[i]['erro']})" for i in errors)
        print(f"  com erro no juiz (fora da comparação): {listed}")
    if missing:
        print(f"  ausentes da saída do juiz (fora da comparação): {', '.join(missing)}")
    if not common:
        sys.exit("Nenhuma pergunta em comum entre o arquivo humano e o juiz.")

    print("\n=== Taxas de aceitação nas mesmas perguntas ===")
    rates(name, {i: reference[i] for i in common})
    rates("juiz", {i: judged[i] for i in common})

    print(f"\n=== Concordância juiz × {name} ({len(common)} perguntas) ===")
    print(f"IC 95% por bootstrap entre colchetes. Tabela: linhas = {name}, colunas = juiz.")
    disagreements: dict[str, list[str]] = {}
    for criterion in CRITERIA:
        ref = [reference[i][criterion] for i in common]
        jud = [judged[i][criterion] for i in common]
        rr, rj = [RANK[x] for x in ref], [RANK[y] for y in jud]
        cr, cj = [x == "sim" for x in ref], [y == "sim" for y in jud]
        print(f"\n{criterion}")
        print(f"  concordância exata: {sum(x == y for x, y in zip(ref, jud)) / len(common):.1%}")
        print(f"  kappa ponderado (linear): {fmt(weighted_kappa(rr, rj), bootstrap(weighted_kappa, rr, rj))}")
        print(f"  alfa de Krippendorff (ordinal): {fmt(krippendorff_ordinal(rr, rj), bootstrap(krippendorff_ordinal, rr, rj))}")
        print(f"  kappa sim × não-sim: {fmt(cohen_kappa(cr, cj), bootstrap(cohen_kappa, cr, cj))}")
        print(f"  AC1 de Gwet sim × não-sim: {fmt(gwet_ac1(cr, cj), bootstrap(gwet_ac1, cr, cj))}")
        table = Counter(zip(ref, jud))
        print("               " + "".join(f"{level:>14}" for level in reversed(LEVELS)))
        for x in reversed(LEVELS):
            print(f"  {x:>12} " + "".join(f"{table[(x, y)]:>14}" for y in reversed(LEVELS)))
        # Problem = not "sim". Precision: of the problems the judge flags, how many the human also flags.
        flagged_both = sum(not x and not y for x, y in zip(cr, cj))
        print(f"  juiz achando problemas (não-sim): precisão {ratio(flagged_both, cj.count(False))} | "
              f"revocação {ratio(flagged_both, cr.count(False))}")
        for i, x, y in zip(common, ref, jud):
            if x != y:
                disagreements.setdefault(i, []).append(f"{criterion} ({name}={x}, juiz={y})")

    ref_ok = ["sim" if all(reference[i][c] == "sim" for c in CRITERIA) else "nao" for i in common]
    jud_ok = ["sim" if all(judged[i][c] == "sim" for c in CRITERIA) else "nao" for i in common]
    print("\naceitavel_estrito")
    print(f"  concordância exata: {sum(x == y for x, y in zip(ref_ok, jud_ok)) / len(common):.1%}")
    print(f"  kappa: {fmt(cohen_kappa(ref_ok, jud_ok), bootstrap(cohen_kappa, ref_ok, jud_ok))}")
    bo_r, bo_j = [x == "sim" for x in ref_ok], [y == "sim" for y in jud_ok]
    print(f"  AC1 de Gwet: {fmt(gwet_ac1(bo_r, bo_j), bootstrap(gwet_ac1, bo_r, bo_j))}")

    print(f"\n=== Divergências ({sum(len(v) for v in disagreements.values())}) ===")
    for question_id in sorted(disagreements):
        print(f"  {question_id}: " + "; ".join(disagreements[question_id]))
    print(f"perguntas com pelo menos uma divergência: {len(disagreements)} de {len(common)}")


if __name__ == "__main__":
    main()
