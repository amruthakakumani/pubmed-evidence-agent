import numpy as np
import pytest

from evidence_agent.thinning import compare, thinned_recall


def test_thinning_by_hand():
    # Rank 2 of 4, keeping 2: the one rival left is the better abstract 1 time in 3.
    assert thinned_recall(np.array([2]), 4, 2, 1) == pytest.approx([2 / 3])
    assert thinned_recall(np.array([1]), 4, 2, 1) == pytest.approx([1])
    assert thinned_recall(np.array([4]), 4, 2, 1) == pytest.approx([0])
    assert thinned_recall(np.array([3, 1]), 10, 10, 2) == pytest.approx([0, 1])


def test_no_gap_when_only_crowding_matters_and_a_gap_when_search_gets_worse():
    rng = np.random.default_rng(0)
    p = rng.beta(0.2, 50, 3_000)
    small = 1 + rng.binomial(999, p)
    steady = {(1_000, 0): small, (50_000, 0): small + rng.binomial(49_000, p)}
    worse = {(1_000, 0): small, (50_000, 0): small + rng.binomial(49_000, np.minimum(1, 5 * p))}
    low, high = compare(steady, 1)["1000"]["ci95"]
    assert low < 0 < high
    assert compare(worse, 1)["1000"]["ci95"][0] > 5
