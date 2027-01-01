"""Forecast recall on a large collection from ranks on a small one. See docs/forecast-plan.md.

For each question, some share p of all abstracts would outrank the right one. If p
follows a beta distribution across questions, the number of abstracts above the
right one is beta-binomial at every collection size.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, gammaln


class RankModel(NamedTuple):
    a: float
    b: float

    def recall(self, k: int, size: int) -> float:
        """Chance that fewer than k of the other abstracts outrank the right one."""
        above = np.arange(k)
        return float(np.exp(_log_chance(above, size - 1, self.a, self.b)).sum())


def _log_chance(above: np.ndarray, others: int, a: float, b: float) -> np.ndarray:
    """Log chance that exactly `above` of `others` abstracts outrank the right one."""
    ways = gammaln(others + 1) - gammaln(above + 1) - gammaln(others - above + 1)
    return ways + betaln(above + a, others - above + b) - betaln(a, b)


def fit(ranks: np.ndarray, size: int, start: RankModel | None = None) -> RankModel:
    """Maximum likelihood, from where each question's abstract came among `size` of them."""
    ranks = np.asarray(ranks)
    if ranks.min() < 1 or ranks.max() > size:
        raise ValueError(f"ranks must be from 1 to {size}")
    if ranks.max() == 1:
        raise ValueError("every rank is 1, so there is nothing to learn from")
    above, count = np.unique(ranks - 1, return_counts=True)

    share, below = count / len(ranks), size - 1 - above

    def loss(log_parameters: np.ndarray) -> tuple[float, np.ndarray]:
        """Minus the average log chance, with its exact slope in log a and log b."""
        a, b = np.exp(log_parameters)
        both = digamma(a + b) - digamma(size - 1 + a + b)
        slope_a = share @ (digamma(above + a) - digamma(a) + both)
        slope_b = share @ (digamma(below + b) - digamma(b) + both)
        value = share @ _log_chance(above, size - 1, a, b)
        return -float(value), -np.array([a * slope_a, b * slope_b])

    found = minimize(
        loss,
        np.log(start or (0.2, 20.0)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-12, 5), (-7, 18)],
    )
    if not found.success:
        raise RuntimeError(f"the rank model did not converge: {found.message}")
    return RankModel(*np.exp(found.x).tolist())


def straight_line(sizes: list[int], recalls: list[float], target: int) -> float:
    """Extend recall against log collection size, kept between 0 and 1."""
    slope, height = np.polyfit(np.log(sizes), recalls, 1)
    return float(np.clip(height + slope * np.log(target), 0, 1))
