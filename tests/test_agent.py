from types import SimpleNamespace as NS

import pytest

from evidence_agent.agent import EvidenceAgent
from evidence_agent.corpus import Passage
from evidence_agent.retrieval import BM25

PASSAGES = [Passage("11", "RESULTS", "Aspirin reduced stroke."), Passage("22", "RESULTS", "Zinc and colds.")]


class ScriptedClient:
    """Stands in for the API and records what the loop sends."""

    def __init__(self, *responses):
        self._responses = iter(responses)
        self.sent = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **request):
        self.sent.append(list(request["messages"]))
        return next(self._responses)


def call(name, id="t1", **arguments):
    return NS(type="tool_use", id=id, name=name, input=arguments)


def turn(*blocks):
    return NS(stop_reason="tool_use", content=list(blocks))


def final(text):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])


def ask(*responses, **kwargs):
    client = ScriptedClient(*responses)
    return EvidenceAgent(BM25(PASSAGES), client, **kwargs).ask("Does aspirin help?"), client


def test_searches_then_answers():
    answer, _ = ask(turn(call("search_abstracts", query="aspirin stroke")),
                    final("It did [PMID:11].\nVerdict: yes"))
    assert (answer.cited, answer.unsupported, answer.verdict) == (["11"], [], "yes")
    assert answer.searches == ["aspirin stroke"]


def test_flags_an_invented_citation():
    answer, _ = ask(final("Proven [PMID:999]. Verdict: yes"))
    assert answer.unsupported == ["999"]


def test_parallel_calls_come_back_in_one_message():
    _, client = ask(turn(call("read_abstract", "a", pmid="11"), call("read_abstract", "b", pmid="22")),
                    final("Verdict: maybe"))
    results = client.sent[1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


@pytest.mark.parametrize("bad", [call("read_abstract", pmid="404"), call("search_abstracts"), call("nope")])
def test_bad_calls_are_returned_as_errors(bad):
    _, client = ask(turn(bad), final("Verdict: maybe"))
    assert client.sent[1][-1]["content"][0]["is_error"]


def test_stops_at_the_turn_limit():
    with pytest.raises(RuntimeError, match="2 turns"):
        ask(*[turn(call("search_abstracts", query="x"))] * 3, max_turns=2)


def test_refusal_is_not_treated_as_an_answer():
    with pytest.raises(RuntimeError, match="refusal"):
        ask(NS(stop_reason="refusal", content=[]))
