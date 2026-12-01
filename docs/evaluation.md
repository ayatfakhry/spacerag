# Evaluation

All numbers come from `python scripts/run_eval.py` (raw output in `docs/results.json`) and `python scripts/make_report.py`.

## Question set

`eval/questions.jsonl` has 52 answerable questions and 16 unanswerable ones, written by hand from passages in the five documents.
Each answerable question lists the phrase(s) that must appear in a passage for it to count as a correct retrieval, and the document that passage must come from.
The unanswerable questions are about spaceflight topics the documents do not cover (for example a Starship payload figure or an ECSS standard) or are off-topic.

Splits:

- **dev** (18 questions): used only to choose the abstention threshold.
- **test** (19 questions): written together with dev, before any result was seen.
- **test2** (13 questions): written after the first results on dev and test were seen, with the threshold already fixed. It was not used to change any setting.
- **test3** (18 questions): written later still, including five near-domain unanswerable questions (topics that appear in the documents but whose specific facts do not). Not used to change any setting.

Retrieval settings (chunk size, pool size of 20, models) were fixed before evaluation and were not tuned on any split.
A retrieval counts as a hit when a returned passage is from the right document and contains every required phrase. This measures whether the answer-bearing text was retrieved. It does not measure whether a person would find the passage well chosen.

## Retrieval, held-out (test + test2 + test3, 38 answerable questions)

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.79 | 0.95 | 0.86 |
| Dense (bge-small-en-v1.5) | 0.68 | 0.92 | 0.78 |
| Hybrid (BM25 + dense, RRF) | 0.74 | 0.95 | 0.84 |
| Hybrid + cross-encoder rerank | 0.79 | 0.97 | 0.88 |

By split:

Test (n=15):

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.73 | 0.93 | 0.81 |
| Dense (bge-small-en-v1.5) | 0.60 | 0.87 | 0.71 |
| Hybrid (BM25 + dense, RRF) | 0.73 | 0.87 | 0.80 |
| Hybrid + cross-encoder rerank | 0.73 | 0.93 | 0.83 |

Test2 (n=10):

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.90 | 1.00 | 0.95 |
| Dense (bge-small-en-v1.5) | 0.70 | 0.90 | 0.78 |
| Hybrid (BM25 + dense, RRF) | 0.70 | 1.00 | 0.85 |
| Hybrid + cross-encoder rerank | 0.90 | 1.00 | 0.95 |

Test3 (n=13):

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.77 | 0.92 | 0.85 |
| Dense (bge-small-en-v1.5) | 0.77 | 1.00 | 0.87 |
| Hybrid (BM25 + dense, RRF) | 0.77 | 1.00 | 0.87 |
| Hybrid + cross-encoder rerank | 0.77 | 1.00 | 0.88 |

Dev (n=14, used for the threshold only):

| Retriever | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 (lexical) | 0.71 | 1.00 | 0.85 |
| Dense (bge-small-en-v1.5) | 0.79 | 0.93 | 0.86 |
| Hybrid (BM25 + dense, RRF) | 0.79 | 0.93 | 0.85 |
| Hybrid + cross-encoder rerank | 0.86 | 1.00 | 0.93 |

Reading the numbers: with this many held-out questions, one question is about 3 points, so small gaps are noise. The data supports these points: the cross-encoder reranker is best or tied-best on Hit@1 and MRR, dense retrieval alone is the weakest, and hybrid fusion did not clearly beat plain BM25 on this corpus. Many questions are fact lookups with distinctive terms, which favours lexical matching.

## Abstention

The reranker's top score for the best passage is compared with a threshold (3.07, picked on dev).

| Split | Answered when answerable | Abstained when unanswerable |
|---|---|---|
| Dev (14 / 4) | 1.00 | 0.75 |
| Test (15 / 4) | 0.93 | 1.00 |
| Test2 (10 / 3) | 1.00 | 1.00 |
| Test3 (13 / 5) | 1.00 | 1.00 |

On dev, one near-domain unanswerable question (Starship payload) scored higher than some answerable ones, so no single threshold separates every case. A cross-encoder score is a relevance signal, not proof that the answer is in the text. Only 12 held-out unanswerable questions exist, so the abstention figures are weak evidence.

## Answer faithfulness (held-out)

The default generator is extractive: it returns verbatim segments from the retrieved passages.
Of 38 answerable held-out questions, 37 were answered and the rest abstained. For all 37, the required fact appeared in the cited passages (37/37), and every quoted segment of the answer was found verbatim in a cited passage (37/37).
This checks citation support, which an extractive generator gets almost by construction. It does not show that the quoted segment is the best answer to the question.

## Latency and memory

Measured on one CPU core with a 2 GB container, warm models, 10 questions: median 1.3 s per `/ask`, maximum 2.0 s, peak resident memory about 460 MB. Most of the time is the cross-encoder scoring 20 candidate passages. BM25, dense and hybrid retrieval alone take about 1, 11 and 12 ms per query.

## Limits

- Small, hand-written question set. Treat all figures as indicative.
- Hit criteria use phrase matching, so a correct passage worded differently from the key phrase would be counted as a miss.
- The default generator quotes text rather than writing an answer. Questions that need synthesis across passages (for example "how do I mitigate single event latchup?") can come back as an abstention or a partial quote. An optional LLM generator is available (see README) but was only tested with a stub, not scored here.
- Corpus is five NASA documents, about 4,600 passages. Page numbers are PDF page indexes, not printed page labels.

## Experiment: contextual chunk headers (negative result)

Each passage was indexed with its document title and the nearest numbered section heading in front of it (for example "NASA Systems Engineering Handbook > 6.3 Interface Management"), for both BM25 and the embeddings. The index was rebuilt with `python scripts/build_index.py --contextual` and evaluated on the same held-out questions with the same procedure (`docs/results_contextual.json`).

Held-out (38 answerable questions):

| Retriever | Plain: Hit@1 / MRR@5 | With headers: Hit@1 / MRR@5 |
|---|---|---|
| BM25 (lexical) | 0.79 / 0.86 | 0.76 / 0.83 |
| Dense (bge-small-en-v1.5) | 0.68 / 0.78 | 0.66 / 0.74 |
| Hybrid (BM25 + dense, RRF) | 0.74 / 0.84 | 0.71 / 0.81 |
| Hybrid + cross-encoder rerank | 0.79 / 0.88 | 0.79 / 0.88 |

Headers did not help: BM25, dense and hybrid were slightly worse, and the reranked result was unchanged. A likely reason is that heading detection from extracted PDF text is noisy and the headings repeat words already in the passages. The default index therefore stays plain. The option is kept in the code so the result can be reproduced.

## Multi-part questions

Questions that ask for two things ("What is X, and what is Y?") are split at the second question word, and each part is retrieved and answered on its own. The answer then carries one quoted block per part with merged citations. If one part has no support, the answer says so for that part and still answers the other.

`eval/multipart.jsonl` has 8 two-part questions, each built from two facts that single-question tests already verified. A question passes when the cited passages contain both facts.

| Mode | Both parts in the cited passages | At least one part | Mean time per question |
|---|---|---|---|
| Whole question as one query | 3 / 8 | 8 / 8 | 1904 ms |
| Split into parts | 7 / 8 | 8 / 8 | 3216 ms |

Eight questions is a small set, and they were written after the splitter was designed, so read this as a sanity check that splitting helps, not as a measured rate. The cost is time: each part runs its own retrieval and rerank. The splitter only recognises a new question word after a comma, semicolon or "and"; other phrasings are answered as one query.
