"""Search every collection in the plan and save where each question's abstract came.

    python -m evidence_agent.scale_run      # several minutes on 4 cores

Saving the ranks means the analysis can be repeated without searching again.
"""

from __future__ import annotations

import os

# One thread per process: the processes already use every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import corpus, extra
from .corpus import Passage, Question
from .evaluate import gold_ranks
from .extra import Abstract
from .retrieval import BM25, LSA, Hybrid
from .scale import ORDERS, SIZES, collections

RANKS_PATH = Path("results/scale_ranks.json")

_data: tuple[list[Passage], list[Abstract], list[Question]] | None = None


def _start_worker(passages: list[Passage], added: list[Abstract], questions: list[Question]):
    global _data
    _data = passages, added, questions


def search_collection(job: tuple[int, int, tuple[int, ...]]) -> dict:
    """Ranks for all three methods on one collection, with their usual settings."""
    size, order, sizes = job
    passages, added, questions = _data
    [chosen] = [
        c for s, o, c in collections(passages, added, sizes, ORDERS) if (s, o) == (size, order)
    ]
    bm25, lsa = BM25(chosen), LSA(chosen)
    methods = {"bm25": bm25, "lsa": lsa, "hybrid": Hybrid(bm25, lsa)}
    ranks = {name: gold_ranks(method, questions).tolist() for name, method in methods.items()}
    return {"size": size, "order": order, "ranks": ranks}


def run(
    passages: list[Passage],
    added: list[Abstract],
    questions: list[Question],
    sizes: tuple[int, ...] = SIZES,
    workers: int = 4,
) -> dict:
    # Largest first, so that no core sits idle waiting for it at the end.
    jobs = sorted(((s, o, sizes) for s, o, _ in collections(passages, added, sizes)), reverse=True)
    results, start = [], time.time()
    with ProcessPoolExecutor(
        workers, initializer=_start_worker, initargs=(passages, added, questions)
    ) as pool:
        for result in pool.map(search_collection, jobs):
            results.append(result)
            print(
                f"{time.time() - start:5.0f}s  searched {result['size']:,} (order {result['order']})",
                flush=True,
            )
    results.sort(key=lambda r: (r["size"], r["order"]))
    return {"pmids": [q.pmid for q in questions], "collections": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RANKS_PATH)
    args = parser.parse_args()
    passages, questions = corpus.load(corpus.download())
    added = extra.load(questions, extra.download())
    args.out.write_text(json.dumps(run(passages, added, questions), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
