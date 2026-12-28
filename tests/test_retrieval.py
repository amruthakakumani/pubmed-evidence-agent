import json

import pytest

from evidence_agent.corpus import Passage, load
from evidence_agent.retrieval import BM25, LSA, Hybrid, rank_documents, search, split_stems

PASSAGES = [
    Passage("1", "RESULTS", "Statins reduced cholesterol in patients with heart disease."),
    Passage("2", "RESULTS", "Vaccination lowered influenza admissions among older adults."),
    Passage("2", "METHODS", "A cohort of older adults was followed for one influenza season."),
    Passage("3", "RESULTS", "Exercise improved sleep quality in shift workers."),
]


@pytest.mark.parametrize(
    "retriever",
    [BM25(PASSAGES), LSA(PASSAGES), Hybrid(BM25(PASSAGES), LSA(PASSAGES))],
    ids=["bm25", "lsa", "hybrid"],
)
def test_finds_the_matching_document_once(retriever):
    ranked = rank_documents(retriever, "influenza vaccination in older adults")
    assert ranked[0] == "2"
    assert sorted(ranked) == ["1", "2", "3"]


def test_bm25_matches_a_hand_calculation():
    from math import log

    passages = [Passage("1", "", "apple banana"), Passage("2", "", "banana banana cherry cherry")]
    # apple: df=1, N=2, tf=1, length 2, mean length 3
    expected = log(1 + 1.5 / 1.5) * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 3))
    assert BM25(passages).scores("apple")[0] == pytest.approx(expected)


def test_unknown_words_score_zero():
    assert all(score == 0 for _, score in search(BM25(PASSAGES), "zzzz"))


def test_load_leaves_out_the_conclusion(tmp_path):
    record = {"QUESTION": "Q?", "CONTEXTS": ["a", "b"], "LABELS": ["METHODS"],
              "LONG_ANSWER": "secret", "final_decision": "yes"}
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"9": record}))
    passages, questions = load(path)
    assert [(p.section, p.text) for p in passages] == [("METHODS", "a"), ("UNLABELLED", "b")]
    assert questions[0].answer == "yes"


def test_stems_match_across_endings_and_plain_words_do_not():
    passages = [Passage("1", "", "prediction of relapse"), Passage("2", "", "surgery")]
    assert BM25(passages).scores("Can we predict relapses?").tolist() == [0, 0]
    stemmed = BM25(passages, splitter=split_stems)
    assert stemmed.scores("Can we predict relapses?")[0] > 0
    assert stemmed.scores("Can we predict relapses?")[1] == 0


def test_common_words_are_removed_before_stemming():
    assert split_stems("The hospitals and THE hospital") == ["hospit", "hospit"]
