import pytest

from evidence_agent.corpus import Question
from evidence_agent.scale_report import report

SHORT, LONG = "Does it work?", " ".join(["word"] * 15)
QUESTIONS = [Question(str(i), SHORT if i < 100 else LONG, "yes") for i in range(200)]


def collection(size, order, bm25, lsa):
    return {"size": size, "order": order, "ranks": {"bm25": bm25, "lsa": lsa, "hybrid": bm25}}


@pytest.fixture
def saved():
    """At full size BM25 loses 40 short questions and LSA loses 120 of the 200."""
    first = [1] * 200
    return {
        "pmids": [q.pmid for q in QUESTIONS],
        "collections": [
            collection(10, 0, first, first),
            collection(20, 0, [2] * 10 + [1] * 190, first),
            collection(20, 1, [2] * 30 + [1] * 170, first),
            collection(99, 0, [3] * 40 + [1] * 160, [9] * 120 + [1] * 80),
        ],
    }


def test_recall_is_averaged_over_orders_with_their_range(saved):
    middle = report(saved, QUESTIONS)["recall"]["bm25"]["recall@1"]["20"]
    assert (middle["lowest_order"], middle["mean"], middle["highest_order"]) == (0.85, 0.9, 0.95)


def test_falls_and_both_planned_tests(saved):
    result = report(saved, QUESTIONS)
    assert result["fall"]["bm25"]["recall@1"]["mean"] == 0.2
    assert result["fall"]["bm25"]["recall@5"]["mean"] == 0  # rank 3 is still in the top 5
    lsa, short = result["tests"].values()
    assert lsa["mean"] == 0.4 and lsa["p_holm"] < 0.01
    assert (short["short"]["mean"], short["long"]["mean"], short["mean"]) == (0.4, 0, 0.4)
    assert short["p_holm"] >= short["p"]
    assert result["bm25_lead_at_full_size"]["lsa"]["mean"] == 0.4


def test_ranks_for_other_questions_are_refused(saved):
    with pytest.raises(ValueError, match="different questions"):
        report(saved, QUESTIONS[::-1])
