# Plan: do two simple fixes help search?

**Status:** written before running either fix. Results will go in a separate file. Anything decided later will be labelled exploratory.

## Why it matters

[Most misses](retrieval-errors.md) happen because the question and the abstract name the same thing differently. Two cheap fixes target that directly. If they work, a search tool gets better without a neural model. If they do not, that is a reason to try one.

## The fixes

1. **Word endings.** Reduce every word to its stem with the standard Snowball English stemmer, so "predict" and "prediction" match. Applied to questions and abstracts.
2. **Abbreviations.** Learn pairs such as "growth hormone (GH)" from the 1,000 abstracts, using the matching method of [Schwartz and Hearst (2003)](https://biotext.ischool.berkeley.edu/papers/psb03.pdf). When a question contains one form, add the other. An abbreviation with more than one meaning in the abstracts is never spelled out.
3. **Both together.**

Neither fix has a setting to tune. BM25's own settings stay the same.

## Measures

- **Main:** recall@1, compared with plain BM25 on the same 1,000 questions. Difference with a 95% bootstrap interval, and a paired permutation test with Holm correction across the three comparisons.
- **Also reported:** questions fixed and questions broken, recall@5, and recall@1 for short questions.
- **By cause:** how many of the 13 "word form" and 13 "abbreviation" misses each fix repairs.

## Expectations

1. Word endings repair at least 5 of the 13 word-form misses, but also break some questions that worked. Net change in recall@1: between 0 and +1.5 points.
2. Abbreviations repair fewer than 5 of 13. Many of these abstracts never spell the term out, so the pair has to be learned from another abstract, and there are only 1,000.
3. Both together do at least as well as either alone.

## Limits

- **This favours the fixes.** They were chosen after reading the misses on these same questions, so any gain here is likely to be larger than on new questions. A result worth relying on has to be repeated on fresh ones.
- Recall@1 is already 94.7%, so there is little room to improve, and small gains may be too small to tell from chance.
