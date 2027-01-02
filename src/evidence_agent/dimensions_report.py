"""Does a longer vector stop LSA getting worse? The analysis fixed in docs/dimensions-plan.md.

    python -m evidence_agent.dimensions_report   # seconds, uses the saved ranks
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dimensions_run import RANKS_PATH, REPEATED
from .evaluate import bootstrap_ci, holm, paired_permutation_p
from .scale_run import RANKS_PATH as SCALE_PATH
from .thinning import thinned_recall

LONGEST, USUAL, PLAIN = "lsa 1024", f"lsa {REPEATED}", "tfidf"


def points(values: np.ndarray) -> dict:
    """An average per question, in points, with its interval over questions."""
    return {
        "points": round(100 * float(values.mean()), 1),
        "ci95": [round(100 * v, 1) for v in bootstrap_ci(values)],
    }


def report(saved: dict, scale: dict) -> dict:
    if saved["pmids"] != scale["pmids"]:
        raise ValueError("the two sets of ranks are for different questions")
    ranks = {(r["size"], r["version"], r["seed"]): np.array(r["ranks"]) for r in saved["runs"]}
    small, full = min(size for size, *_ in ranks), max(size for size, *_ in ranks)
    before = {c["size"]: c["ranks"] for c in scale["collections"]}
    # A tie broken differently by another machine's arithmetic could move a few ranks.
    same = float((ranks[full, USUAL, 0] == np.array(before[full]["lsa"])).mean())

    first, worse, versions = {}, {}, {}
    for version in dict.fromkeys(name for _, name, _ in ranks):
        at_small, at_full = ranks[small, version, 0], ranks[full, version, 0]
        first[version] = (at_full == 1).astype(float)
        thinned = thinned_recall(at_full, full, small, 1)
        worse[version] = (at_small == 1) - thinned
        versions[version] = {
            "recall@1_small": round(float((at_small == 1).mean()), 4),
            "recall@1_full": round(float(first[version].mean()), 4),
            "recall@1_full_ci95": [round(v, 4) for v in bootstrap_ci(first[version])],
            "recall@5_full": round(float((at_full <= 5).mean()), 4),
            "thinned_to_small": round(float(thinned.mean()), 4),
            "search_got_worse_by": points(worse[version]),
        }

    tests = {
        f"{name} - {USUAL}": {
            **points(first[name] - first[USUAL]),
            "p": paired_permutation_p(first[name], first[USUAL]),
        }
        for name in (LONGEST, PLAIN)
    }
    adjusted = holm([t["p"] for t in tests.values()])
    for test, value in zip(tests.values(), adjusted, strict=True):
        test["p_holm"] = value
    bm25 = (np.array(before[full]["bm25"]) == 1).astype(float)
    return {
        "sizes": [small, full],
        "share_of_ranks_matching_the_earlier_run": same,
        "versions": versions,
        "tests": tests,
        "extra_worsening_of_usual_over_plain": points(worse[USUAL] - worse[PLAIN]),
        "bm25_minus_plain": points(bm25 - first[PLAIN]),
        "recall@1_full_by_seed": {
            seed: round(float((r == 1).mean()), 4)
            for (size, name, seed), r in ranks.items()
            if size == full and name == USUAL
        },
    }


def main() -> None:
    result = report(json.loads(RANKS_PATH.read_text()), json.loads(SCALE_PATH.read_text()))
    Path("results/dimensions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
