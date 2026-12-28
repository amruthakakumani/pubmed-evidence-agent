"""Compare two simple search fixes with plain BM25, following docs/fixes-plan.md."""

from __future__ import annotations

import numpy as np

from .abbreviations import ExpandedBM25
from .corpus import Passage, Question
from .evaluate import bootstrap_ci, gold_ranks, holm, paired_permutation_p, recall_at
from .groups import length
from .retrieval import BM25, Retriever, split_stems


def variants(passages: list[Passage]) -> dict[str, Retriever]:
    plain, stemmed = BM25(passages), BM25(passages, splitter=split_stems)
    return {
        "plain": plain,
        "word endings": stemmed,
        "abbreviations": ExpandedBM25(plain),
        "both": ExpandedBM25(stemmed),
    }


def compare_fixes(
    ranks: dict[str, np.ndarray], questions: list[Question], causes: dict[str, str]
) -> dict:
    """Each fix against plain BM25. `causes` maps a missed question's PMID to its cause."""
    base = recall_at(ranks["plain"], 1)
    short = np.array([length(q.text) == "short" for q in questions])
    cause = np.array([causes.get(q.pmid, "") for q in questions])
    report = {}
    for name, own in ranks.items():
        hits = recall_at(own, 1)
        report[name] = {
            "recall@1": {"mean": float(hits.mean()), "ci95": bootstrap_ci(hits)},
            "recall@5": {"mean": float(recall_at(own, 5).mean())},
            "recall@1_short_questions": float(hits[short].mean()),
        }
        if name != "plain":
            fixed, broken = (hits > base), (hits < base)
            report[name] |= {
                "difference": {
                    "mean": float((hits - base).mean()),
                    "ci95": bootstrap_ci(hits - base),
                },
                "p": paired_permutation_p(hits, base),
                "fixed": int(fixed.sum()),
                "broken": int(broken.sum()),
                "fixed_by_cause": {
                    c: int((fixed & (cause == c)).sum()) for c in sorted(set(causes.values()))
                },
                "broken_pmids": [q.pmid for q, b in zip(questions, broken, strict=True) if b],
            }
    names = [n for n in report if n != "plain"]
    for name, adjusted in zip(names, holm([report[n]["p"] for n in names]), strict=True):
        report[name]["p_holm"] = adjusted
    return report


def run(passages: list[Passage], questions: list[Question], causes: dict[str, str]) -> dict:
    ranks = {name: gold_ranks(r, questions) for name, r in variants(passages).items()}
    return compare_fixes(ranks, questions, causes)
