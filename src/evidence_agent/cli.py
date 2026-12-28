from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import breakdown, fixes, misses
from .corpus import download, load
from .evaluate import compare, gold_ranks
from .retrieval import BM25, LSA, Hybrid, search


def save(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="evidence-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("search", help="search the abstracts, no API key needed").add_argument("query")
    commands.add_parser("ask", help="ask the agent, needs Claude API access").add_argument("question")
    evaluate = commands.add_parser("eval", help="compare the retrievers")
    evaluate.add_argument("--out", type=Path, default=Path("results/retrieval.json"))
    errors = commands.add_parser("errors", help="break recall down by question type")
    errors.add_argument("--out", type=Path, default=Path("results/retrieval_errors.json"))
    fix = commands.add_parser("fixes", help="test word endings and abbreviations")
    fix.add_argument("--out", type=Path, default=Path("results/fixes.json"))
    args = parser.parse_args()

    passages, questions = load(download())
    bm25 = BM25(passages)

    if args.command == "search":
        for passage, score in search(bm25, args.query):
            print(f"{score:6.2f}  PMID {passage.pmid}  {passage.section}\n        {passage.text[:200]}\n")
        return

    if args.command == "ask":
        from .agent import EvidenceAgent

        answer = EvidenceAgent(bm25).ask(args.question)
        print(answer.text)
        if answer.unsupported:
            print("\nWARNING, cited but never retrieved:", ", ".join(answer.unsupported))
        return

    if args.command == "fixes":
        with Path("results/miss_causes.csv").open(newline="", encoding="utf-8") as file:
            causes = {row["pmid"]: row["cause"] for row in csv.DictReader(file)}
        save(fixes.run(passages, questions, causes), args.out)
        return

    lsa = LSA(passages)
    retrievers = {"bm25": bm25, "lsa": lsa, "hybrid": Hybrid(bm25, lsa)}
    if args.command == "errors":
        ranks = {name: gold_ranks(r, questions) for name, r in retrievers.items()}
        report = breakdown.report(ranks, questions)
        report["exploratory_word_overlap"] = misses.word_overlap(bm25, questions, ranks["bm25"])
        listing = misses.list_misses(bm25, questions, ranks["bm25"])
        misses.write(listing, args.out.parent / "misses.json")
    else:
        report = compare(retrievers, questions)
    save(report, args.out)


if __name__ == "__main__":
    main()
