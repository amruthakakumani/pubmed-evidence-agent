import hashlib

import pytest

from evidence_agent.corpus import Question
from evidence_agent.extra import clean, download


def record(pubid, text, question="Something else?"):
    texts = text if isinstance(text, list) else [text]
    labels = [f"S{i}" for i in range(len(texts))]
    return {
        "pubid": pubid,
        "question": question,
        "context": {"contexts": texts, "labels": labels},
        "long_answer": "the conclusion",
    }


QUESTIONS = [Question("1", "Does aspirin help?", "yes")]


def test_blank_sections_go_but_the_rest_keep_their_labels():
    [abstract] = clean([record(2, ["aims", " ", "results"])], QUESTIONS)
    assert [(p.pmid, p.section, p.text) for p in abstract] == [
        ("2", "S0", "aims"),
        ("2", "S2", "results"),
    ]


def test_only_the_first_copy_of_an_abstract_is_kept():
    kept = clean([record(2, "Aspirin works."), record(3, "aspirin  WORKS")], QUESTIONS)
    assert [a[0].pmid for a in kept] == ["2"]


def test_abstracts_that_could_be_a_second_right_answer_are_dropped():
    same_question = record(2, "a trial", question="does aspirin help")
    same_paper = record(1, "another copy of the source paper")
    assert clean([same_question, same_paper, record(3, "  ")], QUESTIONS) == []


def test_conclusions_are_never_indexed():
    [abstract] = clean([record(2, "results")], QUESTIONS)
    assert "conclusion" not in " ".join(p.text for p in abstract)


def test_a_different_file_is_refused(tmp_path):
    path = tmp_path / "file.parquet"
    path.write_bytes(b"abc")
    assert download(path, sha256=hashlib.sha256(b"abc").hexdigest()) == path
    with pytest.raises(ValueError, match="not the expected file"):
        download(path, sha256="0" * 64)


def test_copies_that_share_a_labelled_question_are_all_dropped():
    """This happens once in the real data: one paper listed under three PubMed IDs."""
    copies = [record(i, "a trial", question="Does aspirin help?") for i in (2, 3)]
    assert clean(copies, QUESTIONS) == []
