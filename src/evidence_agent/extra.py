"""The unlabelled PubMedQA abstracts, used to make search harder. See docs/scale-plan.md."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from .corpus import Passage, Question

# Pinned to one version of the dataset, so that everyone tests on the same abstracts.
REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
URL = (
    f"https://huggingface.co/datasets/qiaojin/PubMedQA/resolve/{REVISION}"
    "/pqa_unlabeled/train-00000-of-00001.parquet"
)
SHA256 = "2f390ea5e6e3dc53b2736a52be2f594e05f5d8a599c3de754ad72f1068251e6e"
DEFAULT_PATH = Path("data/pqa_unlabeled.parquet")

Abstract = list[Passage]


def download(path: Path = DEFAULT_PATH, url: str = URL, sha256: str = SHA256) -> Path:
    """Fetch the file once (66 MB) and refuse it if it is not the expected version."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != sha256:
        raise ValueError(f"{path} is not the expected file. Delete it and try again.")
    return path


def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def clean(records: Iterable[dict], questions: list[Question]) -> list[Abstract]:
    """One list of passages per abstract, after the clean-ups fixed in the plan."""
    asked = {normalise(q.text) for q in questions}
    taken = {q.pmid for q in questions}
    seen: set[str] = set()
    kept = []
    for record in records:
        pmid, context = str(record["pubid"]), record["context"]
        passages = [
            Passage(pmid, section, text)
            for section, text in zip(context["labels"], context["contexts"], strict=True)
            if text.strip()
        ]
        content = normalise(" ".join(p.text for p in passages))
        if not content or content in seen or pmid in taken:
            continue
        if normalise(record["question"]) in asked:
            continue
        seen.add(content)
        kept.append(passages)
    return kept


def load(questions: list[Question], path: Path = DEFAULT_PATH) -> list[Abstract]:
    from pyarrow import parquet  # only this experiment needs it

    return clean(parquet.read_table(path).to_pylist(), questions)
