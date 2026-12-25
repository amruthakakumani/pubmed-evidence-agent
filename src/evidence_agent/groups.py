"""Sort questions into groups using only their wording, never a search result."""

from __future__ import annotations

import re

OPENING_VERBS = {
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "should",
    "would", "will", "has", "have", "had", "may", "might", "must",
}  # fmt: skip
SHORT_MAX = 11
MEDIUM_MAX = 14


def form(question: str) -> str:
    """Return "direct" if the question opens with a verb such as "is", else "titled"."""
    first = re.search(r"[a-z]+", question.lower())
    return "direct" if first and first.group() in OPENING_VERBS else "titled"


def length(question: str) -> str:
    """Length band by number of words separated by spaces."""
    words = len(question.split())
    if words <= SHORT_MAX:
        return "short"
    return "medium" if words <= MEDIUM_MAX else "long"
