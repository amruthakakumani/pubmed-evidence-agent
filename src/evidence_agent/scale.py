"""Collections of growing size, each holding the smaller ones. See docs/scale-plan.md."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .corpus import Passage
from .extra import Abstract

SIZES = (1_000, 2_000, 5_000, 10_000, 20_000)
ORDERS = 5


def collections(
    original: list[Passage],
    extra: list[Abstract],
    sizes: tuple[int, ...] = SIZES,
    orders: int = ORDERS,
) -> Iterator[tuple[int, int, list[Passage]]]:
    """(number of abstracts, random order, passages) for every collection in the plan.

    The original abstracts always come first. The smallest and the largest
    collection are the same in every order, so each appears once.
    """
    base = len({p.pmid for p in original})
    total = base + len(extra)
    if min(sizes) < base or max(sizes) >= total:
        raise ValueError(f"sizes must be from {base} to below {total}")
    for order in range(orders):
        shuffled = np.random.default_rng(order).permutation(len(extra))
        for size in sizes:
            if size == base and order > 0:
                continue
            added = [p for i in shuffled[: size - base] for p in extra[i]]
            yield size, order, original + added
    yield total, 0, original + [p for abstract in extra for p in abstract]
