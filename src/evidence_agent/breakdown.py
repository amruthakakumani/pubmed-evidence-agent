"""Retrieval quality by question group, following docs/retrieval-errors-plan.md."""

from __future__ import annotations

import numpy as np

from .corpus import Question
from .evaluate import bootstrap_ci, group_difference, holm, recall_at
from .groups import form, length

SPLITS = {"form": (form, ("direct", "titled")), "length": (length, ("short", "medium", "long"))}
# Each difference is first group minus second, in the direction the plan expects to be positive.
HYPOTHESES = {"form": ("titled", "direct"), "length": ("long", "short")}


def label_questions(questions: list[Question]) -> dict[str, np.ndarray]:
    return {split: np.array([rule(q.text) for q in questions]) for split, (rule, _) in SPLITS.items()}


def group_table(ranks: np.ndarray, labels: dict[str, np.ndarray]) -> dict:
    """Recall for every group that has questions, with intervals but no tests."""
    table = {}
    for split, (_, groups) in SPLITS.items():
        for group in groups:
            own = ranks[labels[split] == group]
            if not len(own):
                continue
            table[f"{split}: {group}"] = {
                "questions": len(own),
                "missed_at_1": int((own > 1).sum()),
                **{
                    f"recall@{k}": {
                        "mean": float(recall_at(own, k).mean()),
                        "ci95": bootstrap_ci(recall_at(own, k)),
                    }
                    for k in (1, 5)
                },
            }
    return table


def planned_tests(ranks: np.ndarray, labels: dict[str, np.ndarray]) -> list[dict]:
    """The two planned recall@1 comparisons, Holm-corrected together."""
    hits = recall_at(ranks, 1)
    tests = [
        {
            "split": split,
            "difference": f"{a} - {b}",
            **group_difference(hits[labels[split] == a], hits[labels[split] == b]),
        }
        for split, (a, b) in HYPOTHESES.items()
    ]
    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = adjusted
    return tests


def within_other_split(ranks: np.ndarray, labels: dict[str, np.ndarray]) -> list[dict]:
    """Repeat each planned difference inside every level of the other split.

    Titled questions tend to be longer, so a gap in one split could really come
    from the other. A gap that survives here is not explained by that overlap.
    These are smaller groups, so they get intervals but no tests.
    """
    hits = recall_at(ranks, 1)
    rows = []
    for split, (a, b) in HYPOTHESES.items():
        other = next(name for name in SPLITS if name != split)
        for level in SPLITS[other][1]:
            inside = labels[other] == level
            group_a, group_b = (hits[inside & (labels[split] == g)] for g in (a, b))
            if len(group_a) and len(group_b):
                result = group_difference(group_a, group_b)
                rows.append(
                    {
                        "difference": f"{a} - {b}",
                        "within": level,
                        "questions": [len(group_a), len(group_b)],
                        "diff": result["diff"],
                        "ci95": result["ci95"],
                    }
                )
    return rows


def report(ranks: dict[str, np.ndarray], questions: list[Question], main: str = "bm25") -> dict:
    """Everything the plan asks for except reading the misses."""
    labels = label_questions(questions)
    return {
        "planned_tests": {"retriever": main, "tests": planned_tests(ranks[main], labels)},
        "within_other_split": {"retriever": main, "rows": within_other_split(ranks[main], labels)},
        "groups": {name: group_table(r, labels) for name, r in ranks.items()},
    }
