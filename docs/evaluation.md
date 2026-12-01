# Evaluation

All numbers come from `python scripts/run_eval.py` (output in `docs/results.json`).

## Question set

`eval/questions.jsonl` has 29 answerable questions and 8 unanswerable ones, written by hand from passages in the five documents.
Each answerable question lists the phrase(s) that must appear in a passage for it to count as a correct retrieval, and the document that passage must come from.
The unanswerable questions are about spaceflight topics that the documents do not cover (for example a Starship payload figure or an ECSS standard) or are off-topic.
Questions are split into a dev set (18) and a test set (19). The abstention threshold was chosen on dev only and then applied unchanged to test.

A retrieval counts as a hit when a returned passage is from the right document and contains every required phrase. This measures whether the answer-bearing text was retrieved. It does not measure whether a person would find the passage well chosen.

## Retrieval (test set, n=15 answerable)

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.73 | 0.93 | 0.81 |
| Dense (bge-small-en-v1.5) | 0.60 | 0.87 | 0.71 |
| Hybrid (BM25 + dense, RRF) | 0.73 | 0.87 | 0.80 |
| Hybrid + cross-encoder rerank | 0.73 | 0.93 | 0.83 |

Dev set (n=14), used for choosing the threshold only:

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.71 | 1.00 | 0.85 |
| Dense (bge-small-en-v1.5) | 0.79 | 0.93 | 0.86 |
| Hybrid (BM25 + dense, RRF) | 0.79 | 0.93 | 0.85 |
| Hybrid + cross-encoder rerank | 0.86 | 1.00 | 0.93 |

Reading the numbers: with 15 test questions one question is worth about 7 points, so differences of one or two questions are noise. What the data does support: the cross-encoder reranker gives the best Hit@1 and MRR on both splits, dense retrieval alone was the weakest on test, and hybrid fusion did not clearly beat plain BM25 on this corpus. Many questions in the set are fact lookups with distinctive terms, which favours lexical matching.

## Abstention

The reranker's top score for the best passage is compared with a threshold (3.07, picked on dev).

| Split | Answered when answerable | Abstained when unanswerable |
|---|---|---|
| Dev (14 / 4) | 1.00 | 0.75 |
| Test (15 / 4) | 0.93 | 1.00 |

On dev, one near-domain unanswerable question (Starship payload) scored higher than some answerable ones, so no single threshold separates every case. A cross-encoder score is a relevance signal, not a proof that the answer is in the text.

## Answer faithfulness (test set)

The default generator is extractive: it returns verbatim segments from the retrieved passages.
Of 15 answerable test questions, 14 were answered (the rest abstained). For all 14, the required fact appeared in the cited passages (14/14), and every quoted segment of the answer was found verbatim in a cited passage (14/14).
This checks citation support, which an extractive generator gets almost by construction. It does not show that the quoted segment is the best answer to the question.

## Latency and memory

Measured on one CPU core with a 2 GB container, warm models, 10 questions: median 1.3 s per `/ask`, maximum 2.0 s, peak resident memory about 460 MB. Most of that time is the cross-encoder scoring 20 candidate passages. BM25, dense and hybrid retrieval alone take about 1, 11 and 12 ms per query.

## Limits

- Small, hand-written question set. Treat all figures as indicative.
- Hit criteria use phrase matching, so a correct passage worded differently from the key phrase would be counted as a miss.
- The default generator quotes text rather than writing an answer. Questions that need synthesis across passages (for example "how do I mitigate single event latchup?") can come back as an abstention or a partial quote. An optional LLM generator is available (see README) but was only tested with a stub, not scored here.
- Corpus is five NASA documents, about 4,600 passages. Page numbers are PDF page indexes, not printed page labels.
