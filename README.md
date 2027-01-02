# PubMed Evidence Agent: Cited Answers from Medical Research

An agent that answers yes/no/maybe biomedical questions from PubMed abstracts. It searches, reads, cites its sources, and has every citation checked against what it actually retrieved.

The retrieval underneath is chosen by measurement: three methods compared on 1,000 questions, with confidence intervals and paired tests.

**Who it is for:** researchers doing a first pass over the literature, who need to trace every claim to its source.

## Retrieval results

| Method | Recall@1 (95% CI) | Recall@5 (95% CI) | MRR |
|---|---|---|---|
| **BM25** | **0.947** (0.933–0.960) | **0.981** (0.972–0.989) | **0.962** |
| Hybrid (BM25 + LSA, rank fusion) | 0.882 (0.861–0.901) | 0.966 (0.954–0.977) | 0.919 |
| LSA (256 dimensions) | 0.800 (0.775–0.824) | 0.929 (0.913–0.944) | 0.858 |

BM25 beats the hybrid by 0.044 MRR (95% CI 0.033–0.055; paired permutation test, Holm-corrected p < 0.001), so the agent uses BM25. Fusing in a weaker retriever made results worse.

**Where it fails:** short questions. BM25 misses 8.5% of questions of 11 words or fewer, against 2.2% of those with 15 or more (difference 6.3 points, 95% CI 3.2 to 9.5). In 43 of the 53 misses, the question and the abstract name the same thing differently, such as "polymyalgia rheumatica" and "PMR". [Full error analysis](docs/retrieval-errors.md).

**On a larger collection:** with 62,238 abstracts instead of 1,000, BM25's recall@1 falls to 0.751 (95% CI 0.724–0.777). The other two fall much further. In a blind check, 13% of BM25's misses turned out to be good answers from another abstract. [Full results](docs/scale.md) and [the check](docs/alternatives.md).

**Can a small pilot predict that fall?** Not well. From 5,000 abstracts, every forecast of BM25's recall@1 was at least 8 points too high, and the statistical model built for it lost to a straight line. BM25 falls because more abstracts compete, while LSA also becomes a worse search. [Forecasts and diagnosis](docs/forecast.md).

**Why LSA collapses:** it squeezes each passage into 256 numbers. With 1,024 its recall@1 at full size rises from 0.129 to 0.310, and with no squeeze at all to 0.647, still below BM25. [The experiment](docs/dimensions.md).

![Recall at 1 against collection size for BM25, the hybrid and LSA](docs/scale.svg)

Full numbers: [`results/retrieval.json`](results/retrieval.json).

## How it works

1. **Corpus.** 1,000 labelled [PubMedQA](https://github.com/pubmedqa/pubmedqa) abstracts, split by section. The authors' conclusions are left out so they can't leak the answer.
2. **Agent.** Claude gets two tools, `search_abstracts` and `read_abstract`, and decides when it has enough evidence.
3. **Citation check.** Any cited PMID that no tool returned is flagged as unsupported.

## Run it

```bash
pip install -e ".[agent,scale,dev]"
evidence-agent search "statins and stroke risk"   # no API key needed
evidence-agent eval                               # reproduces the table
evidence-agent errors                             # recall by question type
evidence-agent fixes                              # word endings and abbreviations
python -m evidence_agent.scale_run                # 62,238 abstracts, about 10 minutes
pytest
```

The agent needs Claude API access:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
evidence-agent ask "Does aspirin reduce stroke risk?"
```

## Limits

- **The retrieval task is easy.** Each question was written from one abstract and shares its vocabulary, which favours BM25. The main table has only 1,000 abstracts competing. Scores fall as more are added, and PubMed is far larger than anything tested here.
- **LSA is a light dense baseline.** A neural embedding model could change the ranking and has not been tested.
- **The agent's answers have not been scored yet.** Its loop is tested against a scripted client, not the live model.
- **The citation check catches invented PMIDs only.** It does not verify that an abstract supports the claim.
- Research tool, not medical advice.

## Next

- [ ] Score the agent's verdicts against the PubMedQA labels, with a majority-class baseline
- [x] Add distractor abstracts and measure [how recall falls as the corpus grows](docs/scale.md)
- [x] Read a sample of the new misses: [did another abstract answer the question?](docs/alternatives.md) In 8 of 60, yes
- [x] Test whether [a small pilot can forecast](docs/forecast.md) recall at full size: no, not for the first result
- [x] Find out [why LSA gets worse](docs/dimensions.md) as the collection grows: too few numbers per passage
- [ ] Compare a neural embedding model
- [x] Break errors down by [question type and length](docs/retrieval-errors.md)
- [x] Read the 53 questions BM25 misses and [sort them by cause](docs/retrieval-errors.md#why-search-misses-exploratory)
- [ ] Check a sample of those labels by hand
- [x] Test two fixes, [word endings and abbreviations](docs/fixes.md): no clear win, and abbreviations made search worse

Data: PubMedQA (Jin et al., 2019), MIT licence.
