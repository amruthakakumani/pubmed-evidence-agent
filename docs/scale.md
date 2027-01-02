# How does search hold up as the collection grows?

**BM25 bends, the others break.** With 62 times as many abstracts, BM25 still puts the right one first for 75.1% of questions, down from 94.7%. LSA falls from 80.0% to 12.9%, and the hybrid from 88.2% to 37.0%.

The [plan](scale-plan.md) and the analysis code were both committed before any score was seen.

![Recall at 1 against collection size for BM25, the hybrid and LSA](scale.svg)

```bash
pip install -e ".[scale]"
python -m evidence_agent.scale_run      # about 10 minutes on 4 cores, 66 MB download
python -m evidence_agent.scale_report   # seconds, uses the saved ranks
python -m evidence_agent.scale_chart
```

## Results

The same 1,000 questions at every size. Sizes in between are averages over five random choices of extra abstracts.

**Right abstract first (recall@1)**

| Abstracts | BM25 | Hybrid | LSA |
|---|---|---|---|
| 1,000 | 0.947 | 0.882 | 0.800 |
| 2,000 | 0.931 | 0.811 | 0.634 |
| 5,000 | 0.902 | 0.663 | 0.420 |
| 10,000 | 0.869 | 0.561 | 0.303 |
| 20,000 | 0.833 | 0.472 | 0.216 |
| **62,238** | **0.751** (0.724–0.777) | 0.370 (0.341–0.400) | 0.129 (0.108–0.150) |

**Right abstract in the first five (recall@5)**

| Abstracts | BM25 | Hybrid | LSA |
|---|---|---|---|
| 1,000 | 0.981 | 0.966 | 0.929 |
| 10,000 | 0.951 | 0.757 | 0.496 |
| **62,238** | **0.885** (0.865–0.905) | 0.611 (0.581–0.642) | 0.264 (0.237–0.292) |

## The two planned tests

| Question | Difference in the fall (95% CI) | Holm-corrected p |
|---|---|---|
| Does LSA fall further than BM25? | 47.5 points further (43.4 to 51.5) | < 0.001 |
| Do short questions fall further than long ones under BM25? | 10.4 points further (4.7 to 16.3) | < 0.001 |

Short questions lost 24.6 points and long ones 14.2.

## Against the expectations

1. **BM25 recall@1 between 0.75 and 0.88, and recall@5 above 0.88:** held, but only just. They came out at 0.751 and 0.885, both at the pessimistic end.
2. **LSA falls further than BM25:** held, by far more than expected.
3. **Short questions fall further than long ones:** held.
4. **The random orders differ by less than 1 point:** wrong. They differed by up to 1.2 points for BM25, 2.2 for LSA and 3.9 for the hybrid.

## What it means

- **A score from a small collection says little about a large one.** At 1,000 abstracts, LSA looked 15 points worse than BM25. At 62,238 it is 62 points worse.
- **Test at the size you will use.** A team choosing between BM25 and the hybrid on 1,000 abstracts would have seen a gap of 6.5 points. At full size it is 38.
- **The agent will more often need a second search.** At full size, the first five results miss the source abstract for 11.5% of questions, against 1.9% before. Short questions are the first place to look.

## Limits

- **A "miss" may still be useful.** Another abstract may answer the question just as well, and here it counts as wrong. A [blind check](alternatives.md) of 60 misses found this in 8 of them.
- **LSA kept its 256 dimensions at every size.** More dimensions might slow its fall: [a later check](forecast.md) found that about half of it comes from LSA itself getting worse, not from crowding, and [1,024 dimensions](dimensions.md) raise its recall@1 at full size to 0.310. This is not a verdict on modern neural embeddings, which have not been tested here.
- Each question was written from its own abstract and shares its words, which favours BM25.
- The intervals cover the choice of questions. The choice of extra abstracts adds the small variation described above.
- PubMed is far larger than this. The curve should not be extended to its size.
