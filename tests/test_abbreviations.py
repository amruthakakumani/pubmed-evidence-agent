import pytest

from evidence_agent.abbreviations import ExpandedBM25, find_definitions
from evidence_agent.corpus import Passage
from evidence_agent.retrieval import BM25, split_stems


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Adults with growth hormone (GH) deficiency", [("growth hormone", "GH")]),
        ("patients with polymyalgia rheumatica (PMR).", [("polymyalgia rheumatica", "PMR")]),
        ("the body mass index (BMI; kg/m2)", [("body mass index", "BMI")]),
        ("double-balloon enteroscopy (DBE)", [("double-balloon enteroscopy", "DBE")]),
        ("in 44 cases (median) of asthma", []),
        ("we treated 12 patients (USA)", []),
    ],
)
def test_definitions(text, expected):
    assert find_definitions(text) == expected


PASSAGES = [
    Passage("1", "", "PMR relapse was common over five years"),
    Passage("2", "", "polymyalgia rheumatica (PMR) is treated with steroids"),
    Passage("3", "", "pulmonary disease (PD) and dialysis"),
    Passage("4", "", "peritoneal dialysis (PD) in children"),
]


def test_long_form_in_a_question_finds_abstracts_that_only_use_the_abbreviation():
    question = "polymyalgia rheumatica"
    plain = BM25(PASSAGES)
    assert plain.scores(question)[0] == 0
    assert ExpandedBM25(plain).scores(question)[0] > 0


def test_abbreviations_are_spelled_out_only_when_they_have_one_meaning():
    expanded = ExpandedBM25(BM25(PASSAGES))
    assert expanded.additions("Does PMR return?") == ["polymyalgia rheumatica"]
    assert expanded.additions("Does PD return?") == []
    assert expanded.additions("Does it return?") == []


def test_works_together_with_stemming():
    passages = [Passage("1", "", "growth hormones (GH) were given")]
    expanded = ExpandedBM25(BM25(passages, splitter=split_stems))
    assert expanded.additions("growth hormone therapy") == ["GH"]
