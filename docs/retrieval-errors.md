# Which questions make search fail?

**Short ones.** BM25 misses 8.5% of questions of 11 words or fewer, against 2.2% of those with 15 or more. How the question is phrased made no detectable difference.

The [plan](retrieval-errors-plan.md) was committed before these results. The section on causes is exploratory.

```bash
evidence-agent errors   # reproduces every number, saved in results/retrieval_errors.json
```

## The two planned tests

Difference in BM25 recall@1, on 1,000 questions:

| Comparison | Difference | 95% CI | Holm-corrected p |
|---|---|---|---|
| Long minus short questions | **+6.3 points** | 3.2 to 9.5 | < 0.001 |
| Titled minus direct questions | +0.1 points | −2.8 to 3.0 | 1.0 |

- **Length:** as expected, longer questions do better.
- **Form:** the expected advantage for titled questions did not appear. The sample is too small to rule out a gap of up to about 3 points either way.

## Is it really length?

Titled questions are longer on average, so one split could be hiding inside the other. The length gap appears in both forms:

| Long minus short, within | Difference | 95% CI |
|---|---|---|
| direct questions | +5.6 points | 1.7 to 9.6 |
| titled questions | +7.8 points | 2.2 to 14.3 |

The form gap stays between −1.8 and +0.4 points in all three length bands, and every interval includes zero.

## All three search methods

Recall@1 with 95% CI. Descriptive only, no tests.

| Question length | Questions | BM25 | Hybrid | LSA |
|---|---|---|---|---|
| Short (up to 11 words) | 398 | 0.915 (0.887–0.942) | 0.837 (0.799–0.874) | 0.731 (0.688–0.774) |
| Medium (12 to 14) | 286 | 0.958 (0.934–0.979) | 0.888 (0.850–0.927) | 0.815 (0.769–0.860) |
| Long (15 or more) | 316 | 0.978 (0.959–0.994) | 0.934 (0.902–0.959) | 0.873 (0.835–0.908) |

All three do worse on short questions, and BM25 leads in every band. So sending short questions to one of the other two methods would not help.

## Why search misses (exploratory)

**Mostly because the question and the abstract name the same thing differently.** All 53 misses were read and given one main cause:

| Main cause | Misses | Example |
|---|---|---|
| Different words | 17 | "undescended testes" is "cryptorchidism" |
| Abbreviation | 13 | "polymyalgia rheumatica" is only ever "PMR" |
| Word form | 13 | "Korea" is "Korean" |
| Vague question | 5 | "Is it better to be big?", about hospital mergers |
| Close competitor | 5 | two abstracts about amblyopia |

The first three add up to 43 of 53 (81%). BM25 only matches identical words, so to it "PMR" and "polymyalgia rheumatica" have nothing in common. The labels were made by Claude and have not been checked by a person ([guide](miss-causes-guide.md), [labels](../results/miss_causes.csv)).

A count that does not depend on those labels points the same way. On average, an abstract contains 74% of the question's words when it is ranked first, but only 37% when it is missed (a gap of 36 points, 95% CI 30 to 42).

| Question words found in its abstract | Questions | Missed | Recall@1 (95% CI) |
|---|---|---|---|
| 0 or 1 | 20 | 18 | 0.100 (0.000–0.250) |
| 2 or 3 | 108 | 21 | 0.806 (0.731–0.880) |
| 4 or 5 | 260 | 6 | 0.977 (0.958–0.992) |
| 6 or more | 612 | 8 | 0.987 (0.977–0.995) |

This also suggests why short questions fail more: with fewer words, one mismatch can remove most of the evidence.

## What to do with this

Show more than one result for short questions: BM25 has the right abstract in its top 5 for 97.2% of them, against 91.5% at rank 1. The causes also suggested three fixes. Two have been [tested](fixes.md): matching word endings gave no clear gain, and adding abbreviations made search worse. The third, a search method that recognises similar meanings, has not been tested yet.

## Limits

- The causes were sorted by one reader, an AI, after seeing the data. Some misses fit more than one cause.
- Length was observed, not assigned. Short questions may also be vaguer or cover more common topics, so adding words to a question might not fix it.
- These are the same 1,000 questions as the published comparison, not fresh data.
- Only 1,000 abstracts compete here. The gap could differ on all of PubMed.
