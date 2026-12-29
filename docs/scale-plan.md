# Plan: how does search hold up as the collection grows?

**Status:** written before searching any of the larger collections. Anything decided later will be labelled exploratory.

## Why it matters

BM25 puts the right abstract first for 94.7% of questions, but only 1,000 abstracts compete. A real collection is far larger. Someone planning a search tool needs to know how much of that score survives, and whether the best method at 1,000 is still the best at 60 times the size.

## The extra abstracts

The unlabelled part of [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) holds 61,249 more abstracts, under the MIT licence. They are a fair test because they look like the originals. This was checked before writing the plan:

| | Original 1,000 | Extra 61,249 |
|---|---|---|
| Average words | 200.2 | 198.7 |
| Average sections | 3.4 | 3.3 |
| Median PubMed ID (rises with date) | 20,337,538 | 20,152,350 |
| Abstracts shared between the two | 0 | 0 |

Three small clean-ups, decided now: drop 30 blank sections, keep one copy of each repeated abstract (10 extra copies), and drop the 2 abstracts whose own question is the same as one of the 1,000. The authors' conclusions are left out, as before.

*Added after loading the data, before any search:* this leaves 61,238 extra abstracts, 62,238 in all. The two same-question abstracts turned out to be copies of each other, and of the paper that question came from.

## Design

- The 1,000 questions stay the same. Only the number of competing abstracts changes.
- **Sizes:** 1,000, 2,000, 5,000, 10,000, 20,000 and everything (about 62,000). Every collection contains the original 1,000.
- **Nested:** each collection contains the smaller ones, so a change comes from what was added.
- **Five random orders** of the extra abstracts for the sizes in between, to see how much the choice of abstracts matters. The smallest and largest have only one version.
- **Methods:** BM25, LSA and the hybrid, with their current settings. Nothing is tuned.

## Measures

- **Main:** recall@1 and recall@5 at each size. Recall@5 matters most for the agent, which reads the top results rather than only the first.
- **The fall:** recall at 1,000 minus recall at full size, for each method, with a 95% bootstrap interval over questions.
- **Two tests**, on recall@1, with Holm correction:
  1. Does LSA fall further than BM25? Paired by question.
  2. Do short questions (11 words or fewer) fall further than long ones (15 or more) under BM25? Two separate groups.

## Expectations

1. BM25 recall@1 falls to between 0.75 and 0.88 at full size, and recall@5 stays above 0.88.
2. LSA falls further than BM25. It squeezes every abstract into 256 numbers, and similar abstracts are harder to tell apart when there are more of them.
3. Short questions fall further than long ones, because they give search less to go on.
4. The five random orders differ by less than 1 point at each size.

## Limits, stated in advance

- **A "miss" may still be useful.** Among 62,000 abstracts, another one may answer the question just as well. Only the source abstract counts as right, so the fall will look worse than it would to a reader.
- The questions share words with their source abstracts, which favours BM25 at every size.
- PubMed holds tens of millions of records. The results will not be stretched to that size.
