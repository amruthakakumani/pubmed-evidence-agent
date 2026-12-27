"""Evidence for reading the questions BM25 gets wrong."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .corpus import Question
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


def write(entries: list[dict], path: Path) -> None:
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
