import numpy as np

from evidence_agent.corpus import Passage, Question
from evidence_agent.misses import list_misses
from evidence_agent.retrieval import BM25

PASSAGES = [
    Passage("1", "METHODS", "DBE was performed on 66 patients"),
    Passage("1", "RESULTS", "endoscopic therapy stopped the bleeding"),
    Passage("2", "RESULTS", "double balloon enteroscopy found a tumour"),
]


def test_only_misses_are_listed_with_the_words_that_failed():
    bm25 = BM25(PASSAGES)
    questions = [
        Question("1", "Double balloon enteroscopy: does it stop bleeding?", "yes"),
        Question("2", "Can enteroscopy find a tumour?", "yes"),
    ]
    (entry,) = list_misses(bm25, questions, np.array([2, 1]))
    assert entry["pmid"] == "1" and entry["ranked_first"] == "2"
    assert entry["words_found"] == ["bleeding"]  # found in the second section
    assert {"balloon", "double", "enteroscopy"} <= set(entry["words_missing"])


def test_words_are_lower_case_and_not_stemmed():
    words = BM25(PASSAGES).words("The Hospitals and THE hospital")
    assert words == {"hospitals", "hospital"}
