import numpy as np

from evidence_agent.abbreviations import ExpandedBM25
from evidence_agent.corpus import Passage, Question
from evidence_agent.fixes import compare_fixes, where_additions_land
from evidence_agent.retrieval import BM25


def test_counts_fixed_and_broken_questions_by_cause():
    questions = [Question(str(i), "Is it safe?", "yes") for i in range(5)]
    ranks = {
        "plain": np.array([1, 1, 2, 3, 9]),
        "word endings": np.array([1, 2, 1, 1, 9]),  # fixes 2 and 3, breaks 1
        "abbreviations": np.array([1, 1, 2, 3, 9]),  # changes nothing
    }
    causes = {"2": "word form", "3": "abbreviation", "4": "word form"}
    report = compare_fixes(ranks, questions, causes)
    endings, nothing = report["word endings"], report["abbreviations"]
    assert (endings["fixed"], endings["broken"], endings["broken_pmids"]) == (2, 1, ["1"])
    assert endings["fixed_by_cause"] == {"abbreviation": 1, "word form": 1}
    assert np.isclose(endings["difference"]["mean"], 0.2)
    assert nothing["difference"]["mean"] == 0 and nothing["p"] == 1
    assert endings["p_holm"] >= endings["p"]


def test_additions_are_split_by_whether_the_right_abstract_uses_them():
    passages = [
        Passage("1", "", "growth hormone (GH) was given"),
        Passage("2", "", "growth hormone levels in children"),
    ]
    questions = [Question(p, "Does growth hormone help?", "yes") for p in ("1", "2")]
    plain = BM25(passages)
    ranks = {"plain": np.array([2, 1]), "abbreviations": np.array([1, 2])}
    counts = where_additions_land(plain, ExpandedBM25(plain), ranks, questions)
    assert counts["own abstract uses an added form"] == {"questions": 1, "fixed": 1, "broken": 0}
    assert counts["own abstract uses none"] == {"questions": 1, "fixed": 0, "broken": 1}
