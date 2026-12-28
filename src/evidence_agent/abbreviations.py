"""Learn abbreviations from the abstracts and add the missing form to a question.

The matching follows Schwartz and Hearst (2003), "A simple algorithm for
identifying abbreviation definitions in biomedical text": for "long form (SF)",
walk backwards through both until every letter of the short form is placed.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .corpus import Passage
from .retrieval import BM25

DEFINITION = re.compile(r"([^()\[\];:]+)\(([^()\s,;]{2,10})[),;]")


def long_form(before: str, short: str) -> str | None:
    """The words just before the bracket that `short` stands for, if there are any."""
    size = len(short)
    text = " ".join(before.split()[-min(size + 5, size * 2) :])
    at = len(text)
    for position in range(size - 1, -1, -1):
        letter = short[position].lower()
        if not letter.isalnum():
            continue
        at -= 1
        # The first letter of the abbreviation has to start a word.
        while at >= 0 and (
            text[at].lower() != letter or (position == 0 and at > 0 and text[at - 1].isalnum())
        ):
            at -= 1
        if at < 0:
            return None
    found = text[at:].strip()
    return found if len(found) > size and short.lower() not in found.lower().split() else None


def find_definitions(text: str) -> list[tuple[str, str]]:
    """(long form, abbreviation) pairs defined in a text."""
    pairs = []
    for before, short in DEFINITION.findall(text):
        # At least two capitals keeps out bracketed words such as "(median)".
        if sum(c.isupper() for c in short) >= 2 and (found := long_form(before, short)):
            pairs.append((found, short))
    return pairs


class ExpandedBM25:
    """BM25 that adds the other form of any abbreviation it knows to the question."""

    def __init__(self, bm25: BM25):
        self.passages = bm25.passages
        self._bm25 = bm25
        self.short_forms: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.long_forms: dict[str, dict[tuple[str, ...], str]] = defaultdict(dict)
        for passage in bm25.passages:
            self._learn(passage)

    def _learn(self, passage: Passage) -> None:
        for long, short in find_definitions(passage.text):
            key = tuple(self._bm25.splitter(long))
            if key:
                self.short_forms[key].add(short)
                self.long_forms[short].setdefault(key, long)

    def additions(self, question: str) -> list[str]:
        """The forms to add to this question, in a fixed order."""
        words = self._bm25.splitter(question)
        added: set[str] = set()
        for start in range(len(words)):
            for end in range(start + 1, len(words) + 1):
                added |= self.short_forms.get(tuple(words[start:end]), set())
        for token in re.findall(r"[\w-]+", question):
            meanings = self.long_forms.get(token, {})
            if len(meanings) == 1:  # more than one meaning would be a guess
                added |= set(meanings.values())
        return sorted(added)

    def scores(self, query: str) -> np.ndarray:
        return self._bm25.scores(" ".join([query, *self.additions(query)]))
