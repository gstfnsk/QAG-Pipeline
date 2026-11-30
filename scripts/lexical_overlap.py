#!/usr/bin/env python3
"""Measure how much each question copies words from its passage.

For every question: the share of its content-word lemmas that also appear in
the passage (unigram overlap) and the share of its consecutive content-lemma
pairs that also appear in the passage (bigram overlap, i.e. copied phrases).
Lemmas come from spaCy (pt_core_news_md), so "avaliadas" and "avaliar" match.

The same measure can be computed on a SQuAD-format file (e.g. PT-SQuAD, the
Portuguese translation of SQuAD 1.1 from Paula et al., 2024) for comparison.
SQuAD paragraphs are much longer than our passages, so each SQuAD question is
compared only with the sentence that contains its answer.

PT-SQuAD (pt_train-v1.1.json) is public, in the repository of Paula et al. (2024):
https://github.com/felipesfpaula/qgen_submission

Usage:
    python lexical_overlap.py --dataset qa_dataset.json > overlap.txt
    python lexical_overlap.py --squad pt_train-v1.1.json --amostra-squad 5000 > overlap_squad.txt

Requires: pip install spacy && python -m spacy download pt_core_news_md

Only aggregated numbers are printed. Input files are only read, never changed.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

SPACY_MODEL = "pt_core_news_md"
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
BANDS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def load_spacy():
    try:
        import spacy
    except ImportError:
        sys.exit("spaCy não instalado. Rode: pip install spacy && python -m spacy download pt_core_news_md")
    return spacy.load(SPACY_MODEL, disable=["ner"])


def content_lemmas(doc) -> list[str]:
    return [t.lemma_.lower() for t in doc if (t.pos_ in CONTENT_POS and not t.is_stop and t.is_alpha) or t.like_num]


def overlap(question_lemmas: list[str], passage_lemmas: list[str]) -> tuple[float | None, float | None]:
    if not question_lemmas:
        return None, None
    passage_set = set(passage_lemmas)
    unigram = sum(lemma in passage_set for lemma in question_lemmas) / len(question_lemmas)
    question_pairs = list(zip(question_lemmas, question_lemmas[1:]))
    if not question_pairs:
        return unigram, None
    passage_pairs = set(zip(passage_lemmas, passage_lemmas[1:]))
    bigram = sum(pair in passage_pairs for pair in question_pairs) / len(question_pairs)
    return unigram, bigram


# Pronouns and demonstratives that point outside the question ("ela", "esse", "deste sistema").
LOOSE_REFERENCES = {"ele", "ela", "eles", "elas", "isso", "isto", "aquilo", "este", "esta", "estes", "estas",
                    "esse", "essa", "esses", "essas", "aquele", "aquela", "aqueles", "aquelas"}
LENGTH_BANDS = [(0, 10), (10, 20), (20, 40), (40, None)]


def is_anchor(token) -> bool:
    """Proper nouns and numbers: specific details that have no synonym."""
    return token.pos_ == "PROPN" or token.like_num


def is_content(token) -> bool:
    return (token.pos_ in CONTENT_POS and not token.is_stop and token.is_alpha) or token.like_num


def report(name: str, pairs: list[tuple[str, str]], nlp) -> None:
    """pairs: (question, passage). Prints aggregated overlap and specificity statistics."""
    unigrams, bigrams, unigrams_no_anchor = [], [], []
    anchor_shares, has_anchor, lengths, loose = [], [], [], []
    by_length: dict[tuple, list[float]] = {band: [] for band in LENGTH_BANDS}
    questions = nlp.pipe((q for q, _ in pairs), batch_size=256)
    passages = nlp.pipe((p for _, p in pairs), batch_size=64)
    for number, (q_doc, p_doc) in enumerate(zip(questions, passages), start=1):
        q_content = [t for t in q_doc if is_content(t)]
        q_lemmas = [t.lemma_.lower() for t in q_content]
        p_lemmas = content_lemmas(p_doc)
        unigram, bigram = overlap(q_lemmas, p_lemmas)
        if unigram is not None:
            unigrams.append(unigram)
            anchors = [t for t in q_content if is_anchor(t)]
            anchor_shares.append(len(anchors) / len(q_content))
            has_anchor.append(bool(anchors))
            common = [t.lemma_.lower() for t in q_content if not is_anchor(t)]
            if common:
                passage_set = set(p_lemmas)
                unigrams_no_anchor.append(sum(lemma in passage_set for lemma in common) / len(common))
            size = len(p_lemmas)
            for low, high in LENGTH_BANDS:
                if size >= low and (high is None or size < high):
                    by_length[(low, high)].append(unigram)
        if bigram is not None:
            bigrams.append(bigram)
        lengths.append(sum(1 for t in q_doc if t.is_alpha))
        loose.append(any(t.lemma_.lower() in LOOSE_REFERENCES and t.pos_ in {"PRON", "DET"} for t in q_doc))
        if number % 2000 == 0:
            print(f"  {name}: {number:,} de {len(pairs):,}", file=sys.stderr)

    print(f"\n=== {name} ===")
    print(f"perguntas: {len(pairs):,} | com palavras de conteúdo: {len(unigrams):,}")
    for label, values in (("palavras (unigramas)", unigrams), ("pares de palavras (bigramas)", bigrams)):
        if not values:
            continue
        print(f"{label}: média {statistics.mean(values):.1%} | mediana {statistics.median(values):.1%}")
    print("distribuição da sobreposição de palavras:")
    for low, high in BANDS:
        share = sum(low <= v < high for v in unigrams) / len(unigrams)
        print(f"  {low:.0%}–{min(high, 1):.0%}: {share:.1%}")
    print(f"perguntas com todas as palavras de conteúdo na passagem: {sum(v == 1 for v in unigrams) / len(unigrams):.1%}")

    print("\n-- especificidade da pergunta --")
    print(f"tamanho da pergunta (palavras): média {statistics.mean(lengths):.1f} | mediana {statistics.median(lengths):.0f}")
    print(f"âncoras (nomes próprios e números) entre as palavras de conteúdo: média {statistics.mean(anchor_shares):.1%}")
    print(f"perguntas com pelo menos uma âncora: {sum(has_anchor) / len(has_anchor):.1%}")
    print(f"perguntas com pronome ou demonstrativo solto (ele, ela, isso, esse, este...): {sum(loose) / len(loose):.1%}")
    if unigrams_no_anchor:
        print(f"sobreposição SEM âncoras (só substantivos comuns, verbos, adjetivos, advérbios): "
              f"média {statistics.mean(unigrams_no_anchor):.1%} | mediana {statistics.median(unigrams_no_anchor):.1%} "
              f"(n = {len(unigrams_no_anchor):,})")

    print("\n-- sobreposição de palavras por tamanho da passagem (palavras de conteúdo) --")
    for (low, high), values in by_length.items():
        label = f"{low}+" if high is None else f"{low}-{high - 1}"
        if values:
            print(f"  {label:>6}: média {statistics.mean(values):.1%} (n = {len(values):,})")


def dataset_pairs(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    return [(q["pergunta"], q["passagem"].replace(" [...] ", " ")) for questions in data.values() for q in questions]


def squad_pairs(path: Path, nlp, sample: int | None, seed: int) -> list[tuple[str, str]]:
    """(question, sentence that contains the answer) for each SQuAD question."""
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    items = [(qa, paragraph["context"]) for article in data["data"] for paragraph in article["paragraphs"]
             for qa in paragraph["qas"] if qa.get("answers")]
    if sample and sample < len(items):
        items = random.Random(seed).sample(items, sample)
    pairs = []
    for qa, context in items:
        start = qa["answers"][0]["answer_start"]
        doc = nlp(context)
        sentence = next((s.text for s in doc.sents if s.start_char <= start < s.end_char), context)
        pairs.append((qa["question"], sentence))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, help="Dataset {projeto: [{pergunta, resposta, passagem}]}.")
    parser.add_argument("--squad", type=Path, help="Arquivo no formato do SQuAD (ex.: PT-SQuAD).")
    parser.add_argument("--amostra-squad", type=int, default=5000, help="Perguntas do SQuAD sorteadas (padrão 5000).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.dataset and not args.squad:
        parser.error("Informe --dataset, --squad ou os dois.")

    nlp = load_spacy()
    if args.dataset:
        report(f"dataset ({args.dataset.name})", dataset_pairs(args.dataset), nlp)
    if args.squad:
        report(f"SQuAD ({args.squad.name}, frase da resposta)", squad_pairs(args.squad, nlp, args.amostra_squad, args.seed), nlp)


if __name__ == "__main__":
    main()
