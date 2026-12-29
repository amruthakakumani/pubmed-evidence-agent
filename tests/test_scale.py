import pytest

from evidence_agent.corpus import Passage
from evidence_agent.scale import collections

ORIGINAL = [Passage(f"o{i}", s, "x") for i in range(3) for s in ("AIMS", "RESULTS")]
EXTRA = [[Passage(f"e{i}", s, "x") for s in ("AIMS", "RESULTS")] for i in range(20)]


def pmids(passages):
    return {p.pmid for p in passages}


def test_sizes_count_abstracts_and_the_ends_appear_once():
    made = list(collections(ORIGINAL, EXTRA, sizes=(3, 5, 10), orders=2))
    assert [(size, order) for size, order, _ in made] == [
        (3, 0), (5, 0), (10, 0), (5, 1), (10, 1), (23, 0),
    ]  # fmt: skip
    for size, _, passages in made:
        assert len(pmids(passages)) == size
        assert len(passages) == 2 * size  # abstracts are never split
        assert passages[:6] == ORIGINAL


def test_each_collection_holds_the_smaller_ones_and_orders_differ():
    made = {(s, o): pmids(p) for s, o, p in collections(ORIGINAL, EXTRA, (3, 5, 10), 2)}
    assert made[3, 0] < made[5, 0] < made[10, 0] < made[23, 0]
    assert made[5, 1] < made[10, 1]
    assert made[10, 0] != made[10, 1]


def test_sizes_that_cannot_be_built_are_refused():
    for sizes in [(2, 5), (3, 23)]:
        with pytest.raises(ValueError, match="sizes must be"):
            list(collections(ORIGINAL, EXTRA, sizes))
