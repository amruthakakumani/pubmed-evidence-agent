"""Evidence for reading the questions BM25 gets wrong."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .corpus import Question
from .evaluate import bootstrap_ci, group_difference, recall_at
from .retrieval import BM25, rank_documents


def abstract_words(bm25: BM25) -> dict[str, set[str]]:
    """Every word in each abstract, across all its sections."""
    words: dict[str, set[str]] = {}
    for passage in bm25.passages:
        words.setdefault(passage.pmid, set()).update(bm25.words(passage.text))
    return words


def list_misses(bm25: BM25, questions: list[Question], ranks: np.ndarray) -> list[dict]:
    """One entry per question whose own abstract was not ranked first, worst first."""
    words = abstract_words(bm25)
    entries = []
    for question, rank in zip(questions, ranks, strict=True):
        if rank == 1:
            continue
        asked = bm25.words(question.text)
        entries.append(
            {
                "pmid": question.pmid,
                "question": question.text,
                "rank": int(rank),
                "ranked_first": rank_documents(bm25, question.text)[0],
                "words_found": sorted(asked & words[question.pmid]),
                "words_missing": sorted(asked - words[question.pmid]),
            }
        )
    return sorted(entries, key=lambda e: (-e["rank"], e["pmid"]))


def word_overlap(bm25: BM25, questions: list[Question], ranks: np.ndarray) -> dict:
    """How many of a question's words its own abstract contains, for hits and misses.

    Exploratory: this was added after the planned tests, so it has intervals and
    no p-values.
    """
    words = abstract_words(bm25)
    asked = [bm25.words(q.text) for q in questions]
    found = np.array([len(a & words[q.pmid]) for a, q in zip(asked, questions, strict=True)])
    share = found / np.array([max(len(a), 1) for a in asked])
    hit = ranks == 1

    gap = group_difference(share[hit], share[~hit])
    table = {
        "share_found": {
            "ranked first": {"mean": float(share[hit].mean()), "ci95": bootstrap_ci(share[hit])},
            "missed": {"mean": float(share[~hit].mean()), "ci95": bootstrap_ci(share[~hit])},
            "difference": {"mean": gap["diff"], "ci95": gap["ci95"]},
        },
        "recall@1_by_words_found": {},
    }
    for low, high in ((0, 1), (2, 3), (4, 5), (6, 99)):
        group = ranks[(found >= low) & (found <= high)]
        if len(group):
            table["recall@1_by_words_found"][f"{low}+" if high == 99 else f"{low}-{high}"] = {
                "questions": len(group),
                "missed": int((group > 1).sum()),
                "mean": float(recall_at(group, 1).mean()),
                "ci95": bootstrap_ci(recall_at(group, 1)),
            }
    return table


def write(entries: list[dict], path: Path) -> None:
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
