# Do two simple fixes help search?

**No clear win, and one made search worse.** Matching word endings may help a little, but the gain is too small to tell from chance here. Adding abbreviations broke more than three times as many questions as it fixed. The agent keeps plain BM25.

The [plan](fixes-plan.md) was committed before either fix was run, and neither was adjusted afterwards.

```bash
evidence-agent fixes   # reproduces every number, saved in results/fixes.json
```

## Results

Same 1,000 questions, each fix against plain BM25:

| Search | Recall@1 (95% CI) | Difference (95% CI) | Holm-corrected p | Fixed | Broken |
|---|---|---|---|---|---|
| Plain BM25 | 0.947 (0.933–0.960) | | | | |
| Word endings | 0.956 (0.943–0.968) | +0.9 points (0.0 to 1.9) | 0.18 | 16 | 7 |
| Abbreviations | 0.932 (0.917–0.947) | **−1.5 points (−2.5 to −0.5)** | 0.017 | 6 | 21 |
| Both | 0.945 (0.931–0.959) | −0.2 points (−1.5 to 1.1) | 0.87 | 20 | 22 |

Recall@5 moved little: 0.981 plain, 0.987 word endings, 0.980 abbreviations, 0.986 both. For short questions, recall@1 was 0.915 plain, 0.932 word endings, 0.887 abbreviations and 0.910 both.

## Against the expectations

1. **Word endings repair at least 5 of the 13 word-form misses, for a net gain of 0 to 1.5 points:** held. It repaired 8, and the net gain was 0.9.
2. **Abbreviations repair fewer than 5 of 13:** held. It repaired 3. The plan did not foresee that it would do harm overall.
3. **Both together do at least as well as either alone:** wrong. Together they did worse than word endings alone.

## Why abbreviations hurt (exploratory)

The fix added a term to 536 questions. What happened depended on whether the right abstract used that term:

| The question's own abstract | Questions | Fixed | Broken |
|---|---|---|---|
| uses an added form | 400 | 6 | 1 |
| uses none of them | 136 | 0 | 20 |

For example, "Does patella position influence ligament balancing in total knee arthroplasty?" gained "TKA". Its own abstract never says "TKA", but others do, so they moved ahead of it. BM25 treats the added form as a new and often rare word, which gives those abstracts credit twice for one idea.

A fairer version would treat "TKA" and "total knee arthroplasty" as one term and count it once. That has not been tested, and testing it on these same questions would favour it.

## Limits

- **These results favour the fixes.** They were chosen after reading the misses on these same questions. Even so, neither gave a clear gain.
- The abbreviation pairs were learned from only 1,000 abstracts, and some are wrong. In a sample of 40 pairs, Claude judged 2 to be wrong.
- Word endings were not shown to be useless. The interval runs from no gain to about 2 points, and a larger set of fresh questions could settle it.
