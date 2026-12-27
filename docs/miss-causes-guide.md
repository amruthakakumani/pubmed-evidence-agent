# How the missed questions were sorted

Exploratory: this guide was written after reading the 53 misses, so the causes were shaped by the same data they describe.

**Who sorted them:** Claude, the AI coding partner on this project, using the list of missing words and the start of each abstract. No person has checked the labels yet, and there was no second reader to measure agreement with.

Each miss gets one main cause. The question to answer is: *why did the right abstract score too low?*

| Cause | Use it when | Example |
|---|---|---|
| **Abbreviation** | the abstract mostly or only uses the short form of a key term | "polymyalgia rheumatica" is always "PMR" |
| **Word form** | the same key word appears with another ending or spelling | "Korea" and "Korean" |
| **Different words** | the abstract expresses the key idea with other words | "undescended testes" and "cryptorchidism" |
| **Vague question** | the question never names its subject | "Is it better to be big?", about hospital mergers |
| **Close competitor** | the key words are there, but another abstract on a similar subject scored higher | two abstracts on amblyopia |

When two causes apply, choose the one affecting the most distinctive word.

The labels, with the evidence for each, are in [`results/miss_causes.csv`](../results/miss_causes.csv). For the first three causes the evidence reads "question's words: abstract's words", sometimes paraphrased.
