# Is LSA held back by too few numbers per abstract?

**Yes, but a longer list is not the best fix.** Going from 256 numbers to 1,024 more than doubled LSA's recall@1 on 62,238 abstracts, from 0.129 to 0.310. Not squeezing the text at all reached 0.647, and BM25 still leads with 0.751.

The [plan](dimensions-plan.md) and the analysis code were both committed before any score was seen.

```bash
pip install -e ".[scale]"
python -m evidence_agent.dimensions_run      # about 20 minutes on 4 cores, 8 GB of memory
python -m evidence_agent.dimensions_report   # seconds, uses the saved ranks
```

## Results

Right abstract first (recall@1), for the same 1,000 questions:

| Version | 1,000 abstracts | 62,238 abstracts (95% CI) | Fall not explained by crowding (95% CI) |
|---|---|---|---|
| LSA, 128 numbers | 0.683 | 0.073 (0.057–0.090) | 35.1 points (32.4 to 37.7) |
| LSA, 256 numbers (the usual) | 0.800 | 0.129 (0.108–0.150) | 34.0 points (31.4 to 36.6) |
| LSA, 512 numbers | 0.876 | 0.227 (0.201–0.253) | 29.5 points (26.9 to 32.1) |
| LSA, 1,024 numbers | 0.901 | 0.310 (0.283–0.340) | 19.5 points (17.2 to 21.8) |
| **Plain TF-IDF, nothing squeezed** | 0.920 | **0.647** (0.616–0.676) | **−0.9 points** (−2.0 to 0.1) |
| BM25, for reference | 0.947 | 0.751 (0.724–0.777) | −0.3 points (−1.1 to 0.5) |

The last column compares the real score at 1,000 abstracts with what the full-size version would score if only 1,000 were left. Zero means that the fall is only crowding.

| Planned test at full size | Difference in recall@1 (95% CI) | Holm-corrected p |
|---|---|---|
| 1,024 numbers against 256 | +18.1 points (15.6 to 20.7) | < 0.001 |
| Plain TF-IDF against 256 | +51.8 points (48.4 to 55.0) | < 0.001 |

The 256 version gave the same rank as the earlier run for every question.

## Against the expectations

1. **More numbers help at every step, reaching 0.20 to 0.45:** held, 0.310.
2. **Plain TF-IDF beats every LSA version but not BM25:** held. BM25 leads it by 10.4 points (8.2 to 12.7).
3. **Plain TF-IDF has a gap within 3 points of zero:** held, −0.9.
4. **Three seeds differ by less than 2 points:** held. They gave 0.129, 0.135 and 0.128.

## What it means

- **The squeeze is the cause.** TF-IDF and LSA use the same words, the same weights and the same score. Only the squeeze differs, and without it the unexplained part of the fall disappears.
- **LSA's promise did not pay off here.** Squeezing is meant to help search match different words with the same meaning. On these questions, what it threw away mattered more at every length tested.
- **Longer lists look fine in a small test.** With 1,000 abstracts, 1,024 numbers trails plain TF-IDF by 2 points. At full size it trails by 34.
- **For this project, BM25 stays.** The question is now whether a neural model, which learns what to keep, does better with a list of similar length. That is the next experiment.

## Limits

- Each question was written from its own abstract and shares its words. That favours methods that keep every word, so LSA may do better on questions in people's own words.
- Lists longer than 1,024 were not tried. The largest one here used about 7 GB of memory, and longer ones need more. Plain TF-IDF shows what is reached with no squeeze at all.
- Only one seed was used for the other lengths.
- The result is about LSA and says nothing yet about neural embeddings.
