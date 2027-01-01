"""Forecast full-size recall from small pilots and compare with what happened.

    python -m evidence_agent.forecast_report   # about 10 seconds, no searching

Follows docs/forecast-plan.md. Uses the ranks saved by scale_run.
"""

from __future__ import annotations

import os

# One thread per process: the processes already use every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .forecast import RankModel, fit, straight_line
from .scale_run import RANKS_PATH

PILOTS = (2_000, 5_000, 10_000)
METHODS = ("bm25", "lsa", "hybrid")
FORECASTS = ("no change", "straight line", "rank model")
DRAWS = 400

Ranks = dict[tuple[int, int], np.ndarray]  # (size, order) -> a rank per question


def ranks_for(saved: dict, method: str) -> Ranks:
    return {
        (c["size"], c["order"]): np.array(c["ranks"][method]) for c in saved["collections"]
    }


def recall(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean())


def forecasts(
    ranks: Ranks, pilot: int, k: int, starts: dict[int, RankModel] | None = None
) -> tuple[dict[str, float], dict[int, RankModel]]:
    """Each forecast of full-size recall, averaged over the random orders, and the fits.

    Only collections up to the pilot's size are read. The smallest has one order, shared by all.
    """
    full = max(size for size, _ in ranks)
    found, fits = {name: [] for name in FORECASTS}, {}
    for order in sorted(o for size, o in ranks if size == pilot):
        sizes = sorted({s for s, _ in ranks if s <= pilot})
        inside = [recall(ranks.get((s, order), ranks.get((s, 0))), k) for s in sizes]
        fits[order] = fit(ranks[pilot, order], pilot, (starts or {}).get(order))
        found["no change"].append(inside[-1])
        found["straight line"].append(straight_line(sizes, inside, full))
        found["rank model"].append(fits[order].recall(k, full))
    return {name: float(np.mean(values)) for name, values in found.items()}, fits


def assess(job: tuple[Ranks, int, int, int]) -> dict:
    """Errors in points, with intervals from resampling questions and refitting everything."""
    ranks, pilot, k, draws = job
    full = max(ranks)
    guesses, fits = forecasts(ranks, pilot, k)
    actual = recall(ranks[full], k)
    questions, rng = len(ranks[full]), np.random.default_rng(0)
    errors = []
    for _ in range(draws):
        pick = rng.integers(0, questions, questions)
        sample = {key: r[pick] for key, r in ranks.items()}
        again, _ = forecasts(sample, pilot, k, fits)
        errors.append([again[name] - recall(sample[full], k) for name in FORECASTS])
    spread = 100 * np.array(errors)

    def interval(values: np.ndarray) -> list[float]:
        return [round(float(v), 1) for v in np.quantile(values, [0.025, 0.975])]

    error = {name: 100 * (guesses[name] - actual) for name in FORECASTS}
    return {
        "actual": round(actual, 4),
        "forecasts": {
            name: {
                "recall": round(guesses[name], 4),
                "error_points": round(error[name], 1),
                "ci95": interval(spread[:, i]),
            }
            for i, name in enumerate(FORECASTS)
        },
        "line_error_size_minus_rank_model_error_size": {
            "points": round(abs(error["straight line"]) - abs(error["rank model"]), 1),
            "ci95": interval(np.abs(spread[:, 1]) - np.abs(spread[:, 2])),
        },
        "rank_model_fits": {o: [round(v, 4) for v in f] for o, f in fits.items()},
    }


def report(saved: dict, draws: int = DRAWS) -> dict:
    cells = list(product(METHODS, (1, 5), PILOTS))
    jobs = [(ranks_for(saved, method), pilot, k, draws) for method, k, pilot in cells]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(assess, jobs))
    table: dict = {}
    for (method, k, pilot), result in zip(cells, results, strict=True):
        table.setdefault(method, {}).setdefault(f"recall@{k}", {})[str(pilot)] = result
    return table


def main() -> None:
    result = report(json.loads(RANKS_PATH.read_text()))
    Path("results/forecast.json").write_text(json.dumps(result, indent=2) + "\n")
    for method, by_k in result.items():
        for k, by_pilot in by_k.items():
            for pilot, r in by_pilot.items():
                row = "  ".join(
                    f"{name} {f['error_points']:+.1f} ({f['ci95'][0]:+.1f} to {f['ci95'][1]:+.1f})"
                    for name, f in r["forecasts"].items()
                )
                print(f"{method:7}{k} from {int(pilot):>6,}  actual {r['actual']:.3f}  {row}")
    print("main:", result["bm25"]["recall@1"]["5000"])


if __name__ == "__main__":
    main()
