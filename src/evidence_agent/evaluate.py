"""Retrieval metrics with bootstrap intervals and paired significance tests."""

from __future__ import annotations

import numpy as np

from .corpus import Question
from .retrieval import Retriever


def gold_ranks(retriever: Retriever, questions: list[Question]) -> np.ndarray:
    """1-based rank of each question's source abstract.

    Gives the same ranks as retrieval.rank_documents, without sorting every
    abstract for every question. Each abstract's passages must be next to each
    other. A tie goes to the abstract that comes first in the collection.
    """
    pmids = [p.pmid for p in retriever.passages]
    starts = [i for i, pmid in enumerate(pmids) if i == 0 or pmid != pmids[i - 1]]
    position = {pmids[start]: i for i, start in enumerate(starts)}
    if len(position) != len(starts):
        raise ValueError("an abstract's passages are not next to each other")
    ranks = []
    for question in questions:
        best = np.maximum.reduceat(retriever.scores(question.text), starts)
        own = position[question.pmid]
        ahead = (best > best[own]).sum() + (best[:own] == best[own]).sum()
        ranks.append(1 + int(ahead))
    return np.array(ranks)


def recall_at(ranks: np.ndarray, k: int) -> np.ndarray:
    return (ranks <= k).astype(float)


def bootstrap_ci(
    values: np.ndarray, level: float = 0.95, draws: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Percentile interval for the mean, resampling questions."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_permutation_p(
    a: np.ndarray, b: np.ndarray, draws: int = 10000, seed: int = 0
) -> float:
    """Two-sided p-value for mean(a) != mean(b), flipping signs within question."""
    diff = a - b
    observed = abs(diff.mean())
    signs = np.random.default_rng(seed).choice([-1, 1], size=(draws, len(diff)))
    extreme = np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12
    return float((extreme.sum() + 1) / (draws + 1))


def group_difference(
    a: np.ndarray, b: np.ndarray, draws: int = 5000, seed: int = 0
) -> dict:
    """mean(a) - mean(b) for two separate groups of questions.

    The interval resamples within each group. The two-sided p-value shuffles
    which questions belong to which group. Use paired_permutation_p instead when
    the same questions are scored twice.
    """
    rng = np.random.default_rng(seed)
    observed = a.mean() - b.mean()
    boot = (
        a[rng.integers(0, len(a), (draws, len(a)))].mean(axis=1)
        - b[rng.integers(0, len(b), (draws, len(b)))].mean(axis=1)
    )
    low, high = np.quantile(boot, [0.025, 0.975])

    pooled = np.concatenate([a, b])
    shuffled = rng.permuted(np.tile(pooled, (draws, 1)), axis=1)
    null = shuffled[:, : len(a)].mean(axis=1) - shuffled[:, len(a) :].mean(axis=1)
    extreme = np.abs(null) >= abs(observed) - 1e-12
    return {
        "diff": float(observed),
        "ci95": (float(low), float(high)),
        "p": float((extreme.sum() + 1) / (draws + 1)),
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm's step-down adjustment, returned in the order given."""
    adjusted, running = [0.0] * len(p_values), 0.0
    for position, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, min(1.0, p_values[i] * (len(p_values) - position)))
        adjusted[i] = running
    return adjusted


def compare(retrievers: dict[str, Retriever], questions: list[Question]) -> dict:
    """Metrics per retriever, plus paired tests of reciprocal rank with Holm correction."""
    ranks = {name: gold_ranks(r, questions) for name, r in retrievers.items()}
    metrics = {}
    for name, r in ranks.items():
        columns = {"recall@1": recall_at(r, 1), "recall@5": recall_at(r, 5), "mrr": 1 / r}
        metrics[name] = {
            m: {"mean": float(v.mean()), "ci95": bootstrap_ci(v)} for m, v in columns.items()
        }

    names = list(ranks)
    tests = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff = 1 / ranks[a] - 1 / ranks[b]
            tests.append(
                {
                    "pair": f"{a} - {b}",
                    "mrr_diff": float(diff.mean()),
                    "ci95": bootstrap_ci(diff),
                    "p": paired_permutation_p(1 / ranks[a], 1 / ranks[b]),
                }
            )
    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = adjusted
    return {"n_questions": len(questions), "metrics": metrics, "tests": tests}
