"""Load PubMedQA into passages and evaluation questions."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
DEFAULT_PATH = Path("data/ori_pqal.json")


@dataclass(frozen=True)
class Passage:
    pmid: str
    section: str
    text: str


@dataclass(frozen=True)
class Question:
    pmid: str  # the abstract the question was written from
    text: str
    answer: str  # yes / no / maybe


def download(path: Path = DEFAULT_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def load(path: Path = DEFAULT_PATH) -> tuple[list[Passage], list[Question]]:
    """One passage per abstract section.

    LONG_ANSWER (the authors' conclusion) is left out: it often restates the
    question, so indexing it would leak the answer into retrieval.
    """
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    passages, questions = [], []
    for pmid, record in records.items():
        labels = record.get("LABELS", [])
        for i, text in enumerate(record["CONTEXTS"]):
            section = labels[i] if i < len(labels) else "UNLABELLED"
            passages.append(Passage(pmid, section, text))
        questions.append(Question(pmid, record["QUESTION"], record["final_decision"]))
    return passages, questions
