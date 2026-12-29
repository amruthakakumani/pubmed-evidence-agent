import numpy as np
import pytest

from evidence_agent.corpus import Passage, Question
from evidence_agent.evaluate import (
    bootstrap_ci,
    compare,
    gold_ranks,
    group_difference,
    holm,
    paired_permutation_p,
    recall_at,
)
from evidence_agent.retrieval import BM25, rank_documents


def test_recall():
    assert recall_at(np.array([1, 3, 9]), 3).tolist() == [1, 1, 0]


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(1).normal(size=300)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high


def test_permutation_separates_real_from_null_differences():
    rng = np.random.default_rng(2)
    a = rng.normal(size=200)
    assert paired_permutation_p(a, a) == 1
    assert paired_permutation_p(a + 1, a + rng.normal(scale=0.1, size=200)) < 0.001


def test_permutation_false_positive_rate_is_near_nominal():
    rng = np.random.default_rng(3)
    ps = [paired_permutation_p(rng.normal(size=40), rng.normal(size=40), draws=400) for _ in range(400)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09


def test_holm_never_lowers_a_p_value():
    passages = [Passage(str(i), "", w) for i, w in enumerate(["apple pie", "plum tart", "fig jam"])]
    questions = [Question("0", "apple", "yes"), Question("2", "fig", "no")]
    report = compare({n: BM25(passages) for n in "abc"}, questions)
    assert len(report["tests"]) == 3
    assert all(t["p_holm"] >= t["p"] for t in report["tests"])
    assert report["metrics"]["a"]["recall@1"]["mean"] == 1


def test_group_difference_direction_and_size():
    a, b = np.repeat([1.0, 0.0], [90, 10]), np.repeat([1.0, 0.0], [60, 60])
    result = group_difference(a, b)
    assert np.isclose(result["diff"], 0.4)
    assert result["ci95"][0] > 0.2 and result["p"] < 0.001
    assert np.isclose(group_difference(b, a)["diff"], -0.4)


def test_group_difference_calibration_at_the_planned_sizes_and_recall():
    """No true difference: count false alarms and how often the interval holds 0."""
    rng = np.random.default_rng(4)
    runs = [
        group_difference(
            rng.binomial(1, 0.947, 398).astype(float),
            rng.binomial(1, 0.947, 316).astype(float),
            draws=300,
            seed=i,
        )
        for i in range(400)
    ]
    assert np.mean([r["p"] < 0.05 for r in runs]) < 0.08
    assert np.mean([r["ci95"][0] <= 0 <= r["ci95"][1] for r in runs]) > 0.90


def test_holm_matches_a_worked_example():
    # Smallest p is tripled, the next doubled, and no later value may drop below it.
    assert np.allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]
    assert holm([]) == []


@pytest.mark.parametrize("levels", [3, 1000], ids=["many ties", "few ties"])
def test_gold_ranks_match_sorting_every_abstract(levels):
    rng = np.random.default_rng(0)
    passages = [Passage(str(i // 3), "", "") for i in range(60)]

    class Fixed:
        def __init__(self):
            self.passages = passages
            self.table = {str(q): rng.integers(0, levels, 60) / levels for q in range(20)}

        def scores(self, query):
            return self.table[query]

    retriever = Fixed()
    questions = [Question(str(i), str(i), "yes") for i in range(20)]
    slow = [rank_documents(retriever, q.text).index(q.pmid) + 1 for q in questions]
    assert gold_ranks(retriever, questions).tolist() == slow


def test_gold_ranks_refuse_an_abstract_in_two_places():
    passages = [Passage(p, "", "word") for p in ("1", "2", "1")]
    with pytest.raises(ValueError, match="next to each other"):
        gold_ranks(BM25(passages), [Question("1", "word", "yes")])
