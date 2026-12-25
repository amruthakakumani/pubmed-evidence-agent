# Plan: which questions make search fail?

**Status:** written before breaking any search result down by question type. Results will be added in a separate file. Anything decided later will be labelled exploratory.

## Why it matters

BM25 finds the right abstract first for 94.7% of questions. An average can hide a group of questions where search is much worse. Someone building a medical search tool needs to know which questions to rewrite, or to send to a second method.

## Groups

The rules use only the wording of the question. The sizes were counted before this plan was written; no search result was looked at by group.

| Split | Group | Rule | Questions |
|---|---|---|---|
| Form | direct | starts with a verb such as "is", "does" or "can" | 655 |
| | titled | anything else, often a topic, a colon and then a question | 345 |
| Length | short | 11 words or fewer | 398 |
| | medium | 12 to 14 words | 286 |
| | long | 15 words or more | 316 |

## Hypotheses

1. **Form:** BM25 recall@1 differs between direct and titled questions. Expected direction: titled is higher, because a title names its topic.
2. **Length:** BM25 recall@1 differs between short and long questions. Expected direction: long is higher, because there are more words to match.

## Analysis

- **Main measure:** recall@1 for BM25, the best retriever so far.
- **Effect size:** difference in recall@1 between the two groups, with a 95% bootstrap interval that resamples questions within each group.
- **Test:** two-sided permutation test that shuffles the group labels, with Holm correction across the two hypotheses.
- **Overlap between the splits:** 43% of titled questions are long, against 25% of direct ones. Each comparison will therefore be repeated within the levels of the other split.
- **Descriptive only, no tests:** the medium group, recall@5, and the same tables for LSA and the hybrid.
- **Reading the misses:** every BM25 miss at rank 1 will be read and sorted by cause. This part is exploratory.

## What this sample can detect

With recall near 94.7%, 80% power and a 2.5% threshold per test, the smallest detectable differences are about 4.6 points for form and 5.2 points for length. A result that is not significant will be reported as "too small to tell", not as "no difference".

## Limits

- All 1,000 questions were already used in the published comparison, so this explains known results. It does not test on fresh data.
- Group membership is observed, not assigned. A gap shows where search fails, not that wording causes it.
