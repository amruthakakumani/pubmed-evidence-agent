"""A tool-use loop that searches, reads, answers, and has its citations checked."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import Retriever, search

MODEL = "claude-opus-5-6"

SYSTEM = """You answer biomedical research questions using only the PubMed abstracts \
your tools return.

Search first, and search again with different terms when the results do not settle the \
question. Read an abstract in full before relying on it. Cite every claim as [PMID:123]. \
If the abstracts do not answer the question, say so instead of answering from memory. \
This is a research tool, so do not give personal medical advice.

End with one line: Verdict: yes, Verdict: no, or Verdict: maybe."""


def _tool(name: str, description: str, argument: str, meaning: str) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {argument: {"type": "string", "description": meaning}},
            "required": [argument],
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool("search_abstracts", "Find the five best-matching abstract passages.", "query",
          "Search terms, for example a condition and an intervention"),
    _tool("read_abstract", "Read every indexed section of one abstract.", "pmid",
          "A PMID from a search result"),
]


@dataclass
class Answer:
    text: str
    cited: list[str]
    unsupported: list[str]  # cited but never returned by a tool in this run
    verdict: str | None
    searches: list[str] = field(default_factory=list)


class EvidenceAgent:
    def __init__(self, retriever: Retriever, client=None, max_turns: int = 8):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self._retriever = retriever
        self._max_turns = max_turns

    def ask(self, question: str) -> Answer:
        messages = [{"role": "user", "content": question}]
        seen: set[str] = set()
        searches: list[str] = []
        for _ in range(self._max_turns):
            response = self._client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                tools=TOOLS,
                messages=messages,
                output_config={"effort": "medium"},
                cache_control={"type": "ephemeral"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "end_turn":
                text = "".join(b.text for b in response.content if b.type == "text")
                return check(text, seen, searches)
            if response.stop_reason != "tool_use":
                raise RuntimeError(f"Model stopped early: {response.stop_reason}")
            messages.append({"role": "assistant", "content": response.content})
            results = [
                self._run(block, seen, searches)
                for block in response.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"No answer within {self._max_turns} turns")

    def _run(self, block, seen: set[str], searches: list[str]) -> dict:
        error = False
        if block.name == "search_abstracts" and isinstance(block.input.get("query"), str):
            searches.append(block.input["query"])
            hits = [p for p, _ in search(self._retriever, block.input["query"])]
            seen.update(p.pmid for p in hits)
            content = "\n\n".join(f"[PMID:{p.pmid}] {p.section}: {p.text}" for p in hits)
        elif block.name == "read_abstract" and isinstance(block.input.get("pmid"), str):
            pmid = block.input["pmid"]
            sections = [p for p in self._retriever.passages if p.pmid == pmid]
            if sections:
                seen.add(pmid)
            error = not sections
            content = "\n\n".join(f"{p.section}: {p.text}" for p in sections) or (
                f"No abstract with PMID {pmid} is indexed."
            )
        else:
            error, content = True, f"Invalid call to {block.name}: {block.input}"
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": content,
            "is_error": error,
        }


def check(text: str, seen: set[str], searches: list[str]) -> Answer:
    """Flag citations to abstracts the agent never retrieved.

    This catches invented PMIDs. It does not prove the abstract supports the claim.
    """
    cited = list(dict.fromkeys(re.findall(r"PMID:\s*(\d+)", text)))
    verdicts = re.findall(r"Verdict:\s*(yes|no|maybe)\b", text, flags=re.IGNORECASE)
    return Answer(
        text=text,
        cited=cited,
        unsupported=[p for p in cited if p not in seen],
        verdict=verdicts[-1].lower() if verdicts else None,
        searches=searches,
    )
