# Plan: can a small test predict search quality on a large collection?

**Status:** written before any forecast below was fitted.

## Why it matters

The [growth study](scale.md) showed that a score from 1,000 abstracts says little about 62,238. But indexing and searching everything just to choose a method is slow and costly. If a pilot on a few thousand abstracts could forecast the score at full size, a team could find out early whether a search method will hold up.

## The idea

For each question, some share of all abstracts would outrank the right one. Call it *p*. With *M* competitors, the right abstract comes first only if none of them is in that share, which has chance (1 − p)^M. So a question with p = 1 in 10,000 looks solved at 1,000 abstracts and usually fails at 62,238.

A pilot does not show *p* directly, but the ranks carry information about it. The model assumes that *p* follows a beta distribution across questions, fits its two parameters to all 1,000 ranks in the pilot by maximum likelihood (a beta-binomial model), and then works out recall at any size.

## Forecasts compared

All use only the pilot and the smaller collections inside it. None sees the full collection.

1. **No change:** full-size recall equals pilot recall. The baseline, and what a team assumes when it does not think about size.
2. **Straight line:** recall against the logarithm of collection size, fitted to the pilot and the smaller sizes inside it, limited to between 0 and 1.
3. **Rank model:** the beta-binomial model, from the pilot's ranks alone.

## Design

- **Data:** the saved ranks in `results/scale_ranks.json`. Nothing is searched again.
- **Pilot sizes:** 2,000, 5,000 and 10,000 abstracts, each in five random orders. **Main: 5,000**, which is 8% of the full collection.
- **Target:** recall@1 at 62,238, for BM25, LSA and the hybrid. Recall@5 is secondary.
- **Error:** forecast minus actual, in points, averaged over the five orders. The 95% interval comes from resampling questions 400 times and refitting everything, with the actual score taken on the same resampled questions.
- **Main comparison:** size of the straight line's error minus size of the rank model's, for BM25 from 5,000 abstracts, with the same kind of interval. The other combinations are secondary and have no tests.

## Already known

Recall at every size is published, so the errors of the first two forecasts could be worked out by hand from that table: roughly 15 points too high and 8 points too high for BM25. The rank model's forecasts have not been computed.

## Expectations

1. For BM25 from 5,000 abstracts, the rank model is within 3 points of the actual 0.751 and closer than the straight line.
2. For all three methods from 5,000 abstracts, the rank model is within 5 points.
3. The rank model's error shrinks as the pilot grows.

## Limits, stated in advance

- A beta distribution is a convenient shape, not a law. The forecast depends most on very small values of *p*, which a small pilot can barely see.
- The model assumes that added abstracts are like those in the pilot. That is true here because they were drawn at random. It would not be for a collection that grows into new topics.
- It treats each question's *p* as fixed, although search scores shift a little as the collection grows. LSA is rebuilt at every size, so the assumption is weakest there.
- One collection and one set of questions. The results still will not be stretched to the size of PubMed.
