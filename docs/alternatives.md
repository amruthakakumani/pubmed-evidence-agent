# Are the misses really wrong?

**Mostly, yes.** When BM25 failed to put the source abstract first, the abstract it chose instead answered the question in 8 of 60 sampled cases, or 13% (95% CI 5% to 22%). Counting those as right would lift recall@1 on 62,238 abstracts from 0.751 to about 0.784.

The [plan](alternatives-plan.md), including the grades and their definitions, was committed before any abstract was read.

```bash
python -m evidence_agent.alternatives sheet    # rebuilds the grading sheet and its key
python -m evidence_agent.alternatives report   # results/alternatives.json
```

## Results

| Kind of pair | Answers | Related | Unrelated |
|---|---|---|---|
| **First result for a missed question (60)** | **8** | 37 | 15 |
| Hidden check: the source abstract (15) | 15 | 0 | 0 |
| Hidden check: the abstract ranked 50th (15) | 0 | 3 | 12 |

| Recall@1 on 62,238 abstracts | |
|---|---|
| Only the source counts | 0.751 |
| Other abstracts that answer count too | **0.784** (0.763 to 0.805) |

That interval covers only the grading sample, not the choice of questions.

**The hidden checks passed.** Every source abstract was graded as answering and no low-ranked one was.

## Against the expectations

1. **Between 15% and 40% of misses answer the question:** wrong. It was 13%, though the interval reaches 22%.
2. **Most of the rest are related:** held. 37 of the other 52 are on the same subject but leave the question open.

## What it means

- **The fall measured [earlier](scale.md) is mostly real.** Only about 3 of the 20 points lost come from counting good answers as wrong.
- **The typical failure looks convincing.** Most wrong first results are on the right subject but ask something else, such as the length of a drilled tunnel in the knee against its angle, or dental students against medical residents. An agent that reads one and stops could cite it for a claim it does not support.
- **So the agent needs to check that an abstract supports its claim.** That is one of the next steps for this project.

## Limits

- **One grader, and an AI.** Claude graded all 90 pairs. No person has checked them. The grades and a short reason for each are in [`results/alternatives_grades.csv`](../results/alternatives_grades.csv).
- **The grader wrote the plan,** so it knew how many hidden checks there were, though not which pairs they were.
- **The hidden checks were easy.** Each question was written from its source, and abstracts ranked 50th are usually far off. They show the grader was not careless, but say less about close calls.
- When in doubt, the lower grade was used, so 13% may be a little low.
- 60 pairs give a wide interval.
