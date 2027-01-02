# Can a small test predict search quality on a large collection?

**Not well enough to rely on.** From a pilot of 5,000 abstracts, every forecast of BM25's recall@1 at 62,238 was at least 8 points too high. The statistical model built for the job did worse than a straight line. Finding out why showed that BM25 and LSA get worse for different reasons.

The [plan](forecast-plan.md) was committed before any model was fitted.

```bash
python -m evidence_agent.forecast_report   # about 10 seconds, uses the saved ranks
python -m evidence_agent.thinning          # seconds, the exploratory check
```

## Results

Forecast minus actual, in points, from a pilot of 5,000 abstracts (8% of the full collection). Zero is perfect.

| Target at 62,238 abstracts | Actual | No change | Straight line | Rank model |
|---|---|---|---|---|
| **BM25 recall@1 (main)** | 0.751 | +15.1 (13.1 to 17.3) | **+8.2** (6.0 to 10.7) | +11.8 (9.6 to 14.0) |
| LSA recall@1 | 0.129 | +29.1 (26.6 to 31.5) | −12.9 (−14.8 to −10.9) | +20.1 (17.3 to 22.5) |
| Hybrid recall@1 | 0.370 | +29.3 (27.0 to 31.5) | −4.7 (−9.1 to −0.6) | +18.9 (15.4 to 21.5) |
| BM25 recall@5 | 0.885 | +8.1 (6.5 to 9.5) | +5.7 (3.8 to 7.3) | **+1.3** (0.4 to 2.2) |
| LSA recall@5 | 0.264 | +36.5 (33.7 to 38.9) | −9.8 (−15.2 to −4.9) | +16.3 (14.0 to 18.2) |
| Hybrid recall@5 | 0.611 | +22.3 (20.1 to 24.8) | +1.9 (−2.2 to 5.9) | +4.3 (2.2 to 6.3) |

**Main comparison:** the rank model's error for BM25 was 3.6 points larger than the straight line's (95% CI 2.3 to 4.8). For LSA recall@1, the line simply hit its floor and forecast 0%.

Pilots of 2,000 and 10,000 abstracts are in [`results/forecast.json`](../results/forecast.json).

## Against the expectations

1. **Within 3 points for BM25, and better than the line:** wrong on both. It missed by 11.8 and lost.
2. **Within 5 points for all three methods:** wrong for all three.
3. **The error shrinks as the pilot grows:** held. For BM25 recall@1 it went from 14.4 to 11.8 to 9.1 points.

## Why the model failed (exploratory)

The model makes two assumptions. Each question has a fixed share of abstracts that outrank the right one, and that share follows a beta distribution across questions. The first can be tested alone, without assuming any distribution: take the ranks at full size, remove abstracts at random until 5,000 are left, and compare with what was really measured at 5,000. If crowding is the only thing going on, the two agree.

| Recall@1 | Measured at 1,000 | Thinned from full | Gap (95% CI) | Measured at 5,000 | Thinned from full | Gap (95% CI) |
|---|---|---|---|---|---|---|
| BM25 | 0.947 | 0.950 | −0.3 (−1.1 to 0.5) | 0.902 | 0.897 | +0.5 (0.0 to 1.1) |
| LSA | 0.800 | 0.461 | **+34.0** (31.4 to 36.6) | 0.420 | 0.301 | +12.0 (10.5 to 13.4) |
| Hybrid | 0.882 | 0.882 | 0.0 (−1.5 to 1.5) | 0.663 | 0.698 | −3.5 (−4.9 to −2.2) |

- **BM25 falls because of crowding.** Thinning reproduces its score to within 1 point at every size. The fixed share holds, so what failed is the beta distribution. Too many questions have a rival that is about 1 in 10,000, which a pilot of 5,000 rarely contains.
- **LSA itself gets worse.** With only 1,000 abstracts to compete, the version built on the full collection would score 0.461, not 0.800. About half of its 67-point fall is crowding, and the other half is a poorer search. The cause is that 256 numbers per passage have to describe 62 times as many abstracts, which [a later experiment](dimensions.md) confirmed.
- **The hybrid changes too.** Recall@1 looks fine at 1,000, but recall@5 is off by 14.7 points at 10,000. It combines ranks, and LSA's ranks change with size.

## What it means

- **Do not trust a pilot score, or a forecast from one, for recall@1.** Every forecast for BM25 was too high, so a team would be disappointed in the same direction each time.
- **If a tool reads the first five results, a forecast is more useful.** For BM25 recall@5 the rank model was off by 1.3 points, against 8.1 for assuming no change. This was a secondary result, for one method, so it needs checking on other data.
- **Adding abstracts can hurt in two ways.** More rivals affect every method. A method that is rebuilt from the collection can also get worse at its job.

## Limits

- One collection and one set of questions.
- The intervals cover the choice of questions, not the choice of collection.
- The straight line wins here, but it has no reason to hold in general. It missed by 8 points, and it forecast 0% for LSA.
- The explanation was worked out after the model failed, so it should be tested on new data before anyone relies on it.
- None of this says what happens at the size of PubMed.
