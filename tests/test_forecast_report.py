from itertools import pairwise

import numpy as np
import pytest

from evidence_agent.forecast_report import assess, forecasts


def world(questions=1_000, full=60_000, seed=0):
    """Nested collections: each question keeps its p, and ranks only grow as abstracts are added."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.15, 60, questions)
    ranks, sizes = {}, [1_000, 2_000, 5_000]
    base = rng.binomial(sizes[0] - 1, p)
    ranks[sizes[0], 0] = 1 + base
    for order in range(2):
        above = base
        for before, size in pairwise(sizes):
            above = above + rng.binomial(size - before, p)
            ranks[size, order] = 1 + above
    ranks[full, 0] = 1 + above + rng.binomial(full - sizes[-1], p)
    return ranks


def test_the_rank_model_beats_the_simple_forecasts_when_its_assumption_holds():
    result = assess((world(), 5_000, 1, 40))
    low, high = result["forecasts"]["rank model"]["ci95"]
    assert low < 0 < high
    assert result["forecasts"]["no change"]["ci95"][0] > 5
    assert result["line_error_size_minus_rank_model_error_size"]["points"] > 0


def test_forecasts_never_read_anything_larger_than_the_pilot():
    ranks = world()
    before, _ = forecasts(ranks, 2_000, 1)
    for key in ranks:
        if key[0] > 2_000:
            ranks[key] = np.full_like(ranks[key], 999)
    assert forecasts(ranks, 2_000, 1)[0] == before


def test_error_is_forecast_minus_actual_in_points():
    ranks = world()
    result = assess((ranks, 5_000, 5, 5))
    pilot = np.mean([(ranks[5_000, o] <= 5).mean() for o in (0, 1)])
    expected = 100 * (pilot - (ranks[60_000, 0] <= 5).mean())
    assert result["forecasts"]["no change"]["error_points"] == pytest.approx(expected, abs=0.051)
