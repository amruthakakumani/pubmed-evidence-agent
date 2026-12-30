"""Draw recall against collection size as an SVG that suits light and dark pages.

python -m evidence_agent.scale_chart
"""

from __future__ import annotations

import json
import math
from pathlib import Path

WIDTH, HEIGHT = 720, 400
LEFT, RIGHT, TOP, BOTTOM = 56, 130, 72, 52
NAMES = {"bm25": "BM25", "hybrid": "Hybrid", "lsa": "LSA"}

STYLE = """
.bg{fill:#ffffff}.title{fill:#191919;font-size:17px;font-weight:600}.name{fill:#191919;font-weight:600}
.text{fill:#666666}.grid{stroke:#e6e6e6;stroke-width:1}
.bm25{--c:#257de0}.lsa{--c:#f47230}.hybrid{--c:#00b894}
.line{fill:none;stroke:var(--c);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.band{fill:var(--c);opacity:.12}.dot{fill:var(--c);stroke:#ffffff;stroke-width:2}
text{font:13px system-ui,-apple-system,"Segoe UI",sans-serif}
@media (prefers-color-scheme:dark){
.bg{fill:#191919}.title,.name{fill:#efefef}.text{fill:#9c9c9c}.grid{stroke:#333333}.dot{stroke:#191919}
.bm25{--c:#338ced}.lsa{--c:#e76624}.hybrid{--c:#00a888}}
"""


def spread(positions: list[float], gap: float) -> list[float]:
    """Move labels apart, keeping their order, so that none is closer than `gap`."""
    placed: list[float] = []
    for y in positions:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    return placed


def draw(report: dict, measure: str = "recall@1") -> str:
    sizes = report["sizes"]
    recall = {m: report["recall"][m][measure] for m in NAMES}
    lowest = min(recall[m][str(s)]["ci95"][0] for m in NAMES for s in sizes)
    floor = math.floor(lowest * 10) / 10
    start, end = math.log(sizes[0]), math.log(sizes[-1])

    def x(size: float) -> float:
        return LEFT + (math.log(size) - start) / (end - start) * (WIDTH - LEFT - RIGHT)

    def y(value: float) -> float:
        return TOP + (1 - value) / (1 - floor) * (HEIGHT - TOP - BOTTOM)

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
            f'aria-label="Line chart of {measure} against collection size for three search methods">'
        ),
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{WIDTH}" height="{HEIGHT}" rx="8"/>',
        '<text class="title" x="16" y="28">Search gets harder as the collection grows</text>',
        (
            '<text class="text" x="16" y="49">Questions with the right abstract first. '
            "Shaded: 95% interval.</text>"
        ),
    ]
    for step in range(round((1 - floor) * 10) + 1):
        value = floor + step / 10
        parts.append(
            f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(value):.1f}" y2="{y(value):.1f}"/>'
            f'<text class="text" x="{LEFT - 8}" y="{y(value) + 4:.1f}" text-anchor="end">{value:.0%}</text>'
        )
    for size in sizes:
        parts.append(
            f'<text class="text" x="{x(size):.1f}" y="{HEIGHT - BOTTOM + 20}" '
            f'text-anchor="middle">{size:,}</text>'
        )
    middle = (LEFT + WIDTH - RIGHT) / 2
    parts.append(
        f'<text class="text" x="{middle}" y="{HEIGHT - 10}" text-anchor="middle">'
        "Abstracts in the collection (log scale)</text>"
    )
    for method, rows in recall.items():
        top = [f"{x(s):.1f},{y(rows[str(s)]['ci95'][1]):.1f}" for s in sizes]
        bottom = [f"{x(s):.1f},{y(rows[str(s)]['ci95'][0]):.1f}" for s in reversed(sizes)]
        line = [f"{x(s):.1f},{y(rows[str(s)]['mean']):.1f}" for s in sizes]
        parts.append(
            f'<g class="{method}"><polygon class="band" points="{" ".join(top + bottom)}"/>'
            f'<polyline class="line" points="{" ".join(line)}"/>'
            + "".join(
                f'<circle class="dot" r="5" cx="{p.split(",")[0]}" cy="{p.split(",")[1]}"/>'
                for p in line
            )
            + "</g>"
        )
    last = str(sizes[-1])
    ends = sorted((y(recall[m][last]["mean"]), m) for m in NAMES)
    for (_, method), label_y in zip(ends, spread([e[0] for e in ends], 20), strict=True):
        parts.append(
            f'<text class="name" x="{WIDTH - RIGHT + 14}" y="{label_y + 4:.1f}">'
            f"{NAMES[method]} {recall[method][last]['mean']:.1%}</text>"
        )
    return "\n".join([*parts, "</svg>"]) + "\n"


def main() -> None:
    report = json.loads(Path("results/scale.json").read_text())
    Path("docs/scale.svg").write_text(draw(report), encoding="utf-8")


if __name__ == "__main__":
    main()
