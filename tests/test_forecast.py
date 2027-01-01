import numpy as np
import pytest
from scipy.stats import betabinom

from evidence_agent.forecast import RankModel, fit, straight_line


def simulated_ranks(a, b, size, questions, seed=0):
    rng = np.random.default_rng(seed)
    return 1 + rng.binomial(size - 1, rng.beta(a, b, questions))


def test_recall_matches_the_beta_binomial_distribution():
    model = RankModel(0.3, 40.0)
    for k, size in [(1, 500), (5, 500), (5, 60_000)]:
        assert model.recall(k, size) == pytest.approx(betabinom.cdf(k - 1, size - 1, 0.3, 40.0))
    assert model.recall(1, 1) == 1


def test_a_small_pilot_forecasts_a_much_larger_collection():
    """Truth from the same questions' world: ranks drawn directly at the large size."""
    pilot = simulated_ranks(0.15, 60, 5_000, 20_000)
    actual = (simulated_ranks(0.15, 60, 60_000, 200_000, seed=1) == 1).mean()
    model = fit(pilot, 5_000)
    assert model.a == pytest.approx(0.15, rel=0.05)
    assert model.recall(1, 60_000) == pytest.approx(actual, abs=0.01)
    assert abs((pilot == 1).mean() - actual) > 0.1  # assuming no change would be far off


def test_fit_does_not_depend_on_the_starting_point():
    pilot = simulated_ranks(0.1, 100, 2_000, 1_000)
    near, far = fit(pilot, 2_000), fit(pilot, 2_000, start=RankModel(2.0, 2.0))
    assert near.recall(1, 60_000) == pytest.approx(far.recall(1, 60_000), abs=0.002)
    again = fit(pilot, 2_000, start=near)  # starting at the answer must not fail
    assert again.recall(1, 60_000) == pytest.approx(near.recall(1, 60_000), abs=0.002)


def test_impossible_or_uninformative_ranks_are_refused():
    with pytest.raises(ValueError, match="from 1 to 10"):
        fit(np.array([1, 11]), 10)
    with pytest.raises(ValueError, match="nothing to learn"):
        fit(np.ones(50, int), 10)


def test_straight_line_follows_the_logarithm_and_stays_possible():
    assert straight_line([10, 100], [0.9, 0.8], 1_000) == pytest.approx(0.7)
    assert straight_line([10, 100], [0.9, 0.3], 10_000) == 0
