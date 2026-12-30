import xml.etree.ElementTree as ET

from evidence_agent.scale_chart import draw, spread


def row(mean):
    return {"mean": mean, "ci95": [mean - 0.02, mean + 0.02]}


def test_chart_is_valid_and_labels_every_method_at_full_size():
    means = {"bm25": 0.8, "hybrid": 0.79, "lsa": 0.41}
    recall = {m: {"recall@1": {"10": row(0.9), "100": row(v)}} for m, v in means.items()}
    svg = draw({"sizes": [10, 100], "recall": recall})
    text = " ".join(ET.fromstring(svg).itertext())
    assert all(label in text for label in ("BM25 80.0%", "Hybrid 79.0%", "LSA 41.0%", "30%"))
    assert "20%" not in text.replace("120%", "")  # the axis starts just below the data


def test_labels_are_moved_apart_in_order():
    assert spread([10, 12, 60], 20) == [10, 30, 60]
