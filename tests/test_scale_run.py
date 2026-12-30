from evidence_agent.corpus import Passage, Question
from evidence_agent.evaluate import gold_ranks
from evidence_agent.retrieval import BM25
from evidence_agent.scale import collections
from evidence_agent.scale_run import run

TOPICS = ["asthma inhaler", "knee surgery", "breast cancer", "sleep loss"]
ORIGINAL = [Passage(f"o{i}", "", f"{t} trial in adults") for i, t in enumerate(TOPICS)]
EXTRA = [[Passage(f"e{i}", "", f"{TOPICS[i % 4]} study number{i}")] for i in range(12)]
QUESTIONS = [Question(f"o{i}", f"Does {t} matter?", "yes") for i, t in enumerate(TOPICS)]


def test_ranks_are_saved_for_every_collection_and_match_a_direct_search():
    report = run(ORIGINAL, EXTRA, QUESTIONS, sizes=(4, 8), workers=2)
    found = {(c["size"], c["order"]): c["ranks"] for c in report["collections"]}
    direct = {(s, o): p for s, o, p in collections(ORIGINAL, EXTRA, (4, 8))}
    assert found.keys() == direct.keys() and len(found) == 1 + 5 + 1
    assert report["pmids"] == ["o0", "o1", "o2", "o3"]
    for key, passages in direct.items():
        assert found[key]["bm25"] == gold_ranks(BM25(passages), QUESTIONS).tolist()
        assert set(found[key]) == {"bm25", "lsa", "hybrid"}
