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
