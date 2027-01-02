"""Search with LSA at several lengths, and with plain TF-IDF. See docs/dimensions-plan.md.

    python -m evidence_agent.dimensions_run   # several minutes, needs about 8 GB of memory

One version at a time, each using every core, because the largest needs most of the memory.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

from . import corpus, extra
from .corpus import Passage, Question
from .evaluate import gold_ranks
from .retrieval import LSA, Retriever, TfIdf

RANKS_PATH = Path("results/dimensions_ranks.json")
LENGTHS = (128, 256, 512, 1024)
SEEDS = (0, 1, 2)
REPEATED = 256  # the length that is also run with other seeds, on the largest collection


def versions(passages: list[Passage], repeat: bool) -> Iterator[tuple[str, int, Retriever]]:
    """(name, seed, retriever), built one at a time so that only one is in memory."""
    yield "tfidf", 0, TfIdf(passages)
    for length in LENGTHS:
        for seed in SEEDS if repeat and length == REPEATED else SEEDS[:1]:
            yield f"lsa {length}", seed, LSA(passages, length, seed)


def run(passages: list[Passage], added: list[Passage], questions: list[Question]) -> dict:
    results, start = [], time.time()
    for collection, repeat in ((passages, False), (passages + added, True)):
        size = len({p.pmid for p in collection})
        for name, seed, retriever in versions(collection, repeat):
            ranks = gold_ranks(retriever, questions).tolist()
            results.append({"size": size, "version": name, "seed": seed, "ranks": ranks})
            print(f"{time.time() - start:5.0f}s  {size:,} {name} (seed {seed})", flush=True)
    return {"pmids": [q.pmid for q in questions], "runs": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RANKS_PATH)
    args = parser.parse_args()
    passages, questions = corpus.load(corpus.download())
    added = [p for abstract in extra.load(questions, extra.download()) for p in abstract]
    args.out.write_text(json.dumps(run(passages, added, questions), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
