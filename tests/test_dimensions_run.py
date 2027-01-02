import numpy as np
import pytest

from evidence_agent import dimensions_run
from evidence_agent.corpus import Passage, Question
from evidence_agent.dimensions_run import run
from evidence_agent.retrieval import LSA, TfIdf


def made_up(count, seed=0):
    """Each abstract is 12 random words out of 80."""
    rng = np.random.default_rng(seed)
    words = [f"word{i}" for i in range(80)]
    return [Passage(f"{seed}-{i}", "ALL", " ".join(rng.choice(words, 12))) for i in range(count)]


def test_plain_tfidf_is_lsa_with_nothing_squeezed():
    passages = made_up(40)
    query = passages[3].text
    full = LSA(passages, dims=39)  # 40 passages need at most 40 numbers, so almost nothing is lost
    squeezed = LSA(passages, dims=5)
    plain = TfIdf(passages).scores(query)
    near, far = (np.abs(r.scores(query) - plain).max() for r in (full, squeezed))
    assert near < 0.1 < far
    assert plain.argmax() == 3 and plain[3] == pytest.approx(1)


def test_every_version_is_run_and_only_one_is_repeated(monkeypatch):
    monkeypatch.setattr(dimensions_run, "LENGTHS", (4, 8))
    monkeypatch.setattr(dimensions_run, "REPEATED", 8)
    passages = made_up(30)
    questions = [Question(p.pmid, p.text, "yes") for p in passages]
    saved = run(passages, made_up(20, seed=1), questions)
    done = [(r["size"], r["version"], r["seed"]) for r in saved["runs"]]
    assert done == [
        (30, "tfidf", 0), (30, "lsa 4", 0), (30, "lsa 8", 0),
        (50, "tfidf", 0), (50, "lsa 4", 0), (50, "lsa 8", 0), (50, "lsa 8", 1), (50, "lsa 8", 2),
    ]
    assert all(len(r["ranks"]) == 30 for r in saved["runs"])
    assert set(saved["runs"][0]["ranks"]) == {1}
