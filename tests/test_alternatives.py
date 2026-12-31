from collections import Counter

import numpy as np
import pytest

from evidence_agent.alternatives import KINDS, choose, summarise


def test_sample_has_the_planned_kinds_and_never_repeats_a_question():
    ranks = np.array([1, 3] * 200)
    pairs = choose(ranks)
    assert Counter(kind for _, kind in pairs) == KINDS
    assert len({i for i, _ in pairs}) == 90
    assert all((ranks[i] > 1) == (kind == "miss") for i, kind in pairs)
    assert len({kind for _, kind in pairs[:20]}) > 1  # the kinds are mixed together


KEY = (
    [{"item": i, "kind": "miss"} for i in range(60)]
    + [{"item": i, "kind": "source"} for i in range(60, 75)]
    + [{"item": i, "kind": "rank 50"} for i in range(75, 90)]
)


def grades(misses, sources, distant):
    """The first few of each kind are graded as answering, the rest as related."""
    starts = {"miss": (0, misses), "source": (60, sources), "rank 50": (75, distant)}
    found = {}
    for k in KEY:
        start, count = starts[k["kind"]]
        found[k["item"]] = "answers" if k["item"] < start + count else "related"
    return found


def test_adjusted_recall_adds_the_misses_that_answer():
    report = summarise(KEY, grades(15, 14, 1), recall=0.8)
    assert report["misses_that_answer"]["mean"] == 0.25
    assert report["adjusted_recall@1"]["mean"] == pytest.approx(0.85)
    low, high = report["adjusted_recall@1"]["ci95"]
    assert 0.8 < low < 0.85 < high < 0.9
    assert report["grading_is_reliable"]


def test_hidden_checks_catch_a_strict_or_generous_grader():
    assert not summarise(KEY, grades(15, 11, 0), 0.8)["grading_is_reliable"]
    assert not summarise(KEY, grades(15, 15, 4), 0.8)["grading_is_reliable"]


def test_missing_or_unknown_grades_are_refused():
    full = grades(1, 1, 1)
    with pytest.raises(ValueError, match="known grade"):
        summarise(KEY, {k: v for k, v in full.items() if k}, 0.8)
    with pytest.raises(ValueError, match="known grade"):
        summarise(KEY, {**full, 3: "maybe"}, 0.8)
