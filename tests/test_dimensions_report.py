import pytest

from evidence_agent.dimensions_report import report

PMIDS = [str(i) for i in range(200)]


def first_for(count, otherwise=1000):
    """Ranks where the first `count` questions are right and the rest are far off."""
    return [1] * count + [otherwise] * (200 - count)


@pytest.fixture
def saved():
    """Squeezed LSA loses 120 questions as the collection grows, and plain TF-IDF none."""
    small = {"tfidf": 160, "lsa 256": 160, "lsa 1024": 160}
    full = {"tfidf": 160, "lsa 256": 40, "lsa 1024": 100}
    runs = [
        {"size": size, "version": name, "seed": 0, "ranks": first_for(count)}
        for size, counts in ((100, small), (1000, full))
        for name, count in counts.items()
    ]
    runs.append({"size": 1000, "version": "lsa 256", "seed": 1, "ranks": first_for(44)})
    return {"pmids": PMIDS, "runs": runs}


@pytest.fixture
def scale():
    ranks = {"bm25": first_for(180), "lsa": first_for(40), "hybrid": first_for(180)}
    return {"pmids": PMIDS, "collections": [{"size": 1000, "order": 0, "ranks": ranks}]}


def test_report_separates_crowding_from_a_worse_search(saved, scale):
    result = report(saved, scale)
    assert result["versions"]["lsa 256"]["search_got_worse_by"]["points"] == 60
    assert result["versions"]["tfidf"]["search_got_worse_by"]["points"] == 0
    assert result["extra_worsening_of_usual_over_plain"]["points"] == 60
    longer, plain = result["tests"].values()
    assert (longer["points"], plain["points"]) == (30, 60)
    assert plain["p_holm"] < 0.01
    assert result["bm25_minus_plain"]["points"] == 10
    assert result["recall@1_full_by_seed"] == {0: 0.2, 1: 0.22}
    assert result["share_of_ranks_matching_the_earlier_run"] == 1


def test_different_questions_are_refused(saved, scale):
    with pytest.raises(ValueError, match="different questions"):
        report(saved, {**scale, "pmids": PMIDS[::-1]})
