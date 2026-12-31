"""Did the abstract that BM25 put first answer the question anyway? See docs/alternatives-plan.md.

python -m evidence_agent.alternatives sheet    # writes a blind grading sheet and its key
python -m evidence_agent.alternatives report   # joins the finished grades with the key
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import corpus, extra
from .evaluate import bootstrap_ci
from .retrieval import BM25, rank_documents
from .scale import collections
from .scale_run import RANKS_PATH

SHEET = Path("data/alternatives_sheet.txt")  # holds abstracts, so it is not committed
KEY = Path("results/alternatives_key.json")
GRADES = Path("results/alternatives_grades.csv")
KINDS = {"miss": 60, "source": 15, "rank 50": 15}
LEVELS = ("answers", "related", "unrelated")


def choose(ranks: np.ndarray, seed: int = 0) -> list[tuple[int, str]]:
    """(question, kind) in random order. No question is used twice."""
    rng = np.random.default_rng(seed)
    missed = rng.permutation(np.flatnonzero(ranks > 1))[: KINDS["miss"]]
    right = rng.permutation(np.flatnonzero(ranks == 1))[: KINDS["source"] + KINDS["rank 50"]]
    pairs = [(int(i), "miss") for i in missed]
    pairs += [(int(i), "source") for i in right[: KINDS["source"]]]
    pairs += [(int(i), "rank 50") for i in right[KINDS["source"] :]]
    return [pairs[i] for i in rng.permutation(len(pairs))]


def make_sheet() -> None:
    passages, questions = corpus.load(corpus.download())
    added = extra.load(questions, extra.download())
    *_, (size, _, everything) = collections(passages, added, (len(questions),), 1)
    saved = json.loads(RANKS_PATH.read_text())
    [full] = [c for c in saved["collections"] if c["size"] == size]
    bm25 = BM25(everything)
    text: dict[str, list[str]] = {}
    for passage in everything:
        text.setdefault(passage.pmid, []).append(passage.text)

    sheet, key = [], []
    for item, (i, kind) in enumerate(choose(np.array(full["ranks"]["bm25"])), start=1):
        question = questions[i]
        shown = rank_documents(bm25, question.text)[49 if kind == "rank 50" else 0]
        if (shown == question.pmid) != (kind == "source"):
            raise ValueError(f"item {item} does not match the saved ranks")
        sheet.append(f"### {item}\nQ: {question.text}\n{' '.join(text[shown])}\n")
        key.append(
            {"item": item, "kind": kind, "question_pmid": question.pmid, "shown_pmid": shown}
        )
    SHEET.write_text("\n".join(sheet), encoding="utf-8")
    KEY.write_text(json.dumps(key, indent=1) + "\n")


def summarise(key: list[dict], grades: dict[int, str], recall: float) -> dict:
    """Counts for each kind, the share of misses that answer, and the adjusted recall."""
    if {k["item"] for k in key} != grades.keys() or not set(grades.values()) <= set(LEVELS):
        raise ValueError("every item needs exactly one known grade")
    by_kind = {kind: [grades[k["item"]] for k in key if k["kind"] == kind] for kind in KINDS}
    answers = np.array([g == "answers" for g in by_kind["miss"]], dtype=float)
    low, high = bootstrap_ci(answers)
    sources = by_kind["source"].count("answers")
    distant = by_kind["rank 50"].count("answers")
    return {
        "counts": {kind: {g: found.count(g) for g in LEVELS} for kind, found in by_kind.items()},
        "misses_that_answer": {"mean": float(answers.mean()), "ci95": [low, high]},
        "recall@1": recall,
        "adjusted_recall@1": {
            "mean": recall + (1 - recall) * float(answers.mean()),
            "ci95": [recall + (1 - recall) * low, recall + (1 - recall) * high],
        },
        "grading_is_reliable": sources >= 12 and distant <= 3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sheet", "report"])
    if parser.parse_args().action == "sheet":
        make_sheet()
        return
    with GRADES.open(newline="", encoding="utf-8") as file:
        grades = {int(row["item"]): row["grade"] for row in csv.DictReader(file)}
    scale = json.loads(Path("results/scale.json").read_text())
    recall = scale["recall"]["bm25"]["recall@1"][str(scale["sizes"][-1])]["mean"]
    report = summarise(json.loads(KEY.read_text()), grades, recall)
    Path("results/alternatives.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
