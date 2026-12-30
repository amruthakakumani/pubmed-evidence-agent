"""How far does recall fall as the collection grows? The analysis fixed in docs/scale-plan.md.

    python -m evidence_agent.scale_report   # reads the saved ranks, takes seconds
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .corpus import Question, download, load
from .evaluate import bootstrap_ci, group_difference, holm, paired_permutation_p, recall_at
from .groups import length
from .scale_run import RANKS_PATH

METHODS = ("bm25", "lsa", "hybrid")


def hits(saved: dict, method: str, k: int) -> dict[int, np.ndarray]:
    """For each size, a table of 0 and 1: a row per random order, a column per question."""
    table: dict[int, list[np.ndarray]] = {}
    for collection in saved["collections"]:
        ranks = np.array(collection["ranks"][method])
        table.setdefault(collection["size"], []).append(recall_at(ranks, k))
    return {size: np.array(rows) for size, rows in sorted(table.items())}


def describe(rows: np.ndarray) -> dict:
    """Average over orders. The interval covers the choice of questions, the range the orders."""
    by_order = rows.mean(axis=1)
    return {
        "mean": round(float(rows.mean()), 4),
        "ci95": [round(v, 4) for v in bootstrap_ci(rows.mean(axis=0))],
        "lowest_order": round(float(by_order.min()), 4),
        "highest_order": round(float(by_order.max()), 4),
    }


def difference(values: np.ndarray) -> dict:
    return {
        "mean": round(float(values.mean()), 4),
        "ci95": [round(v, 4) for v in bootstrap_ci(values)],
    }


def report(saved: dict, questions: list[Question]) -> dict:
    if saved["pmids"] != [q.pmid for q in questions]:
        raise ValueError("the saved ranks are for different questions")
    recall = {k: {m: hits(saved, m, k) for m in METHODS} for k in (1, 5)}
    sizes = list(recall[1]["bm25"])
    small, full = sizes[0], sizes[-1]

    def fall(method: str, k: int = 1) -> np.ndarray:
        """1 for a question lost between the smallest and largest size, -1 for one gained."""
        return recall[k][method][small][0] - recall[k][method][full][0]

    bands = np.array([length(q.text) for q in questions])
    short, long = fall("bm25")[bands == "short"], fall("bm25")[bands == "long"]
    groups = group_difference(short, long)
    tests = {
        "lsa_falls_further_than_bm25": {
            **difference(fall("lsa") - fall("bm25")),
            "p": paired_permutation_p(fall("lsa"), fall("bm25")),
        },
        "short_questions_fall_further_than_long": {
            "short": difference(short),
            "long": difference(long),
            "mean": round(groups["diff"], 4),
            "ci95": [round(v, 4) for v in groups["ci95"]],
            "p": groups["p"],
        },
    }
    adjusted = holm([t["p"] for t in tests.values()])
    for test, value in zip(tests.values(), adjusted, strict=True):
        test["p_holm"] = value
    at_full = {m: recall[1][m][full][0] for m in METHODS}
    return {
        "sizes": sizes,
        "recall": {
            m: {f"recall@{k}": {str(s): describe(recall[k][m][s]) for s in sizes} for k in (1, 5)}
            for m in METHODS
        },
        "fall": {m: {f"recall@{k}": difference(fall(m, k)) for k in (1, 5)} for m in METHODS},
        "tests": tests,
        "bm25_lead_at_full_size": {
            m: difference(at_full["bm25"] - at_full[m]) for m in ("lsa", "hybrid")
        },
    }


def main() -> None:
    _, questions = load(download())
    result = report(json.loads(RANKS_PATH.read_text()), questions)
    Path("results/scale.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
