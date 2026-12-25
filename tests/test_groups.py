import pytest

from evidence_agent.groups import form, length


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Is visual loss permanent?", "direct"),
        ("Does it work?", "direct"),
        ("Amblyopia: is visual loss permanent?", "titled"),
        ("Island hospitals: are they effective?", "titled"),  # starts with the letters "is"
        ("30-Day mortality: an area of concern?", "titled"),
        ("", "titled"),
    ],
)
def test_form(question, expected):
    assert form(question) == expected


@pytest.mark.parametrize(
    ("words", "expected"),
    [(1, "short"), (11, "short"), (12, "medium"), (14, "medium"), (15, "long")],
)
def test_length_boundaries(words, expected):
    assert length(" ".join(["word"] * words)) == expected
