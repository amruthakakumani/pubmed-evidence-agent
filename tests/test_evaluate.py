import numpy as np

from evidence_agent.corpus import Passage, Question
from evidence_agent.evaluate import bootstrap_ci, compare, paired_permutation_p, recall_at
from evidence_agent.retrieval import BM25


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
