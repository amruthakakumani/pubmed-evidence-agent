# Plan: is LSA held back by too few numbers per abstract?

**Status:** written before any version below was scored. Only the time and memory they need were measured first.

## Why it matters

LSA turns each passage into a list of 256 numbers. Its recall@1 fell from 0.800 at 1,000 abstracts to 0.129 at 62,238, and [a later check](forecast.md) found that about half of the fall comes from LSA itself getting worse. That write-up named a likely cause, 256 numbers having to describe far more text, but did not test it. Someone using this kind of search needs to know whether a longer list fixes it, or whether they should switch method.

## Design

- **Versions:** LSA with 128, 256, 512 and 1,024 numbers, and **plain TF-IDF**, which is what LSA starts from before squeezing. Everything else is the same: same words, same weights, same way of scoring.
- **Collections:** the smallest (1,000 abstracts) and the largest (62,238), with the same 1,000 questions.
- **Randomness:** LSA uses a random starting point. The 256 version is run with three seeds at full size to see how much that matters.
- **Reference:** the saved BM25 ranks. The 256 version with seed 0 must reproduce its saved ranks.

## Measures

- **Main:** recall@1 at full size. Two paired tests with Holm correction: 1,024 numbers against 256, and plain TF-IDF against 256.
- **Getting worse:** recall@1 measured at 1,000, minus what the full-size version would score with only 1,000 abstracts left. Zero means the fall is only crowding. This is the check from [the forecast study](forecast.md). The difference in this gap between 256 numbers and plain TF-IDF is reported with a 95% interval.

## Expectations

1. More numbers help: recall@1 at full size rises at every step, and reaches 0.20 to 0.45 with 1,024.
2. Plain TF-IDF beats every LSA version at full size, but stays below BM25's 0.751.
3. Plain TF-IDF has a gap within 3 points of zero, because nothing is squeezed. LSA with 256 numbers had a gap of 34 points.
4. The three seeds differ by less than 2 points.

If 3 holds and the gap shrinks as the list gets longer, the squeeze is the cause. If plain TF-IDF has a large gap too, the explanation was wrong.

## Limits, stated in advance

- At 1,000 abstracts there are about 3,400 passages, so 1,024 numbers is hardly a squeeze there. That is part of the point, but it means the versions are not equally squeezed at the two sizes.
- This is about LSA. Neural embeddings also use fixed-length lists, but they are learned in a different way, so the result may not carry over.
