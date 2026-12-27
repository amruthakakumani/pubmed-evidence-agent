import csv
import json
from pathlib import Path

import numpy as np

from evidence_agent.corpus import Passage, Question
from evidence_agent.misses import list_misses, word_overlap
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


def test_overlap_counts_each_word_once_and_groups_by_count():
    questions = [
        Question("1", "bleeding bleeding balloon", "yes"),  # 1 of 2 words found
        Question("2", "double balloon enteroscopy tumour", "yes"),  # all 4 found
    ]
    table = word_overlap(BM25(PASSAGES), questions, np.array([2, 1]))
    assert table["share_found"]["missed"]["mean"] == 0.5
    assert table["share_found"]["ranked first"]["mean"] == 1
    groups = table["recall@1_by_words_found"]
    assert groups["0-1"]["missed"] == 1 and groups["4-5"]["missed"] == 0
    assert set(groups) == {"0-1", "4-5"}


def test_every_published_miss_has_exactly_one_valid_cause():
    results = Path(__file__).parents[1] / "results"
    misses = json.loads((results / "misses.json").read_text(encoding="utf-8"))
    with (results / "miss_causes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert sorted(r["pmid"] for r in rows) == sorted(m["pmid"] for m in misses)
    assert {r["cause"] for r in rows} == {
        "abbreviation",
        "word form",
        "different words",
        "vague question",
        "close competitor",
    }
    assert all(r["evidence"] for r in rows)
