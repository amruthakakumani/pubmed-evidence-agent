import numpy as np

from evidence_agent.breakdown import (
    group_table,
    label_questions,
    planned_tests,
    within_other_split,
)
from evidence_agent.corpus import Question

DIRECT_SHORT = "Is it safe?"
TITLED_LONG = "Aspirin: " + "word " * 14 + "?"


def questions(n):
    return [Question(str(i), t, "yes") for i, t in enumerate([DIRECT_SHORT, TITLED_LONG] * n)]


def test_table_counts_misses_per_group():
    ranks = np.array([1, 1, 7, 1, 2, 1])
    table = group_table(ranks, label_questions(questions(3)))
    assert table["form: direct"]["questions"] == 3
    assert table["form: direct"]["missed_at_1"] == 2
    assert np.isclose(table["form: direct"]["recall@5"]["mean"], 2 / 3)
    assert table["length: long"]["missed_at_1"] == 0
    assert "length: medium" not in table  # no such question, so no made-up average


def test_planned_tests_have_the_right_sign_and_correction():
    ranks = np.array([3, 1] * 20)  # every direct, short question misses
    tests = planned_tests(ranks, label_questions(questions(20)))
    assert [t["difference"] for t in tests] == ["titled - direct", "long - short"]
    assert all(t["diff"] == 1 for t in tests)
    assert all(t["p"] < 0.001 and t["p_holm"] >= t["p"] for t in tests)


def test_a_gap_caused_only_by_length_vanishes_within_length_bands():
    """Long questions always hit and short ones never do; form has no effect of its own."""
    form = np.array(["titled"] * 40 + ["direct"] * 40)
    length = np.array(["long"] * 30 + ["short"] * 10 + ["long"] * 10 + ["short"] * 30)
    ranks = np.where(length == "long", 1, 9)
    labels = {"form": form, "length": length}
    assert np.isclose(planned_tests(ranks, labels)[0]["diff"], 0.5)
    rows = within_other_split(ranks, labels)
    by_form = [r["diff"] for r in rows if r["difference"] == "titled - direct"]
    assert by_form == [0, 0]
    assert all(r["diff"] == 1 for r in rows if r["difference"] == "long - short")
