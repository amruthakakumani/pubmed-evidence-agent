# Plan: are the misses really wrong?

**Status:** written before any abstract was graded. Results will go in a separate file. Anything decided later will be labelled exploratory.

## Why it matters

On 62,238 abstracts, BM25 fails to put the source abstract first for 249 of 1,000 questions ([results](scale.md)). But only the source counts as right. If the abstract it put first answers the question just as well, a reader loses nothing, and the 75.1% is too harsh.

## What will be graded

90 pairs of a question and one abstract, in random order:

| Kind | Pairs | Purpose |
|---|---|---|
| The abstract BM25 put first for a missed question | 60 | the real question |
| The source abstract, for questions BM25 got right | 15 | hidden check: should be graded as answering |
| The abstract ranked 50th, for other questions BM25 got right | 15 | hidden check: should mostly not |

**Who grades:** Claude, the AI coding partner on this project. No person has checked the grades. To limit bias, the grading sheet does not say which kind a pair is, and the key is not opened until every grade is saved. The hidden checks show whether the grader is too generous or too strict.

## Grades

| Grade | Use it when the abstract... |
|---|---|
| **answers** | reports results on the same subject, comparison and outcome as the question, so a reader could answer yes, no or maybe from it |
| **related** | is about the same subject, but reports on another comparison, outcome or group, so the question stays open |
| **unrelated** | is about something else |

When in doubt between two grades, choose the lower one. The grade is about whether the question is *addressed*, not whether the abstract agrees with the PubMedQA answer. The authors' conclusions are left out of the abstracts, as everywhere in this project.

## Measures

- **Main:** share of the 60 misses graded **answers**, with a 95% bootstrap interval.
- **Adjusted recall@1:** 0.751 plus 0.249 times that share, with an interval that covers only the grading sample.
- **Reliability:** share of each hidden check graded **answers**. If fewer than 12 of the 15 sources are, or more than 3 of the 15 low-ranked abstracts, the main result will be called unreliable.

## Expectations

1. Between 15% and 40% of the misses are graded **answers**.
2. Most of the rest are **related**, because BM25 rewards shared subject words.

## Limits

- One grader, and an AI. A person should repeat a sample.
- 60 pairs give a wide interval, about 12 points either way.
- Each question was written from its source abstract, so a source may be recognisable from its wording, which makes the hidden check easier than the real task.
