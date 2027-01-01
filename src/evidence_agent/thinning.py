"""Exploratory: does recall fall only because there are more abstracts to compete with?

    python -m evidence_agent.thinning   # seconds, uses the saved ranks

Take each question's rank in the full collection and remove abstracts at random
until a smaller number is left. If crowding were the only thing going on, this
would give the recall that was really measured at the smaller size. A gap means
that the search method itself changes as the collection grows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from .evaluate import bootstrap_ci
from .forecast_report import METHODS, Ranks, ranks_for
from .scale_run import RANKS_PATH


def thinned_recall(full_ranks: np.ndarray, full: int, size: int, k: int) -> np.ndarray:
    """Each question's chance of a top-k rank once only `size` of `full` abstracts are left.

    The right abstract always stays. The number left above it is hypergeometric.
    """
    return hypergeom.cdf(k - 1, full - 1, full_ranks - 1, size - 1)


def compare(ranks: Ranks, k: int) -> dict:
    """Measured recall minus thinned recall at every size below full, in points."""
    full = max(size for size, _ in ranks)
    table = {}
    for size in sorted({s for s, _ in ranks if s < full}):
        measured = np.mean([r <= k for (s, _), r in ranks.items() if s == size], axis=0)
        thinned = thinned_recall(ranks[full, 0], full, size, k)
        gap = 100 * (measured - thinned)
        table[str(size)] = {
            "measured": round(float(measured.mean()), 4),
            "thinned_from_full": round(float(thinned.mean()), 4),
            "gap_points": round(float(gap.mean()), 1),
            "ci95": [round(float(v), 1) for v in bootstrap_ci(gap)],
        }
    return table


def main() -> None:
    saved = json.loads(RANKS_PATH.read_text())
    result = {
        m: {f"recall@{k}": compare(ranks_for(saved, m), k) for k in (1, 5)} for m in METHODS
    }
    Path("results/thinning.json").write_text(json.dumps(result, indent=2) + "\n")
    for method, by_k in result.items():
        for k, by_size in by_k.items():
            for size, r in by_size.items():
                print(
                    f"{method:7}{k} {int(size):>6,}  measured {r['measured']:.3f}  "
                    f"thinned {r['thinned_from_full']:.3f}  gap {r['gap_points']:+5.1f} {r['ci95']}"
                )


if __name__ == "__main__":
    main()
