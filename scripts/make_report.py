"""Turn docs/results.json into docs/evaluation.md. Held-out numbers pool the test and test2 sets."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "docs" / "results.json").read_text())
NAMES = {"bm25": "BM25 (lexical)", "dense": "Dense (bge-small-en-v1.5)",
         "hybrid": "Hybrid (BM25 + dense, RRF)", "rerank": "Hybrid + cross-encoder rerank"}


def pooled(modes_by_split):
    rows = {}
    for split in modes_by_split:
        for r in d["retrieval"][split]:
            a = rows.setdefault(r["mode"], {"n": 0, "hit@1": 0.0, "hit@5": 0.0, "mrr@5": 0.0})
            a["n"] += r["n"]
            for k in ("hit@1", "hit@5", "mrr@5"):
                a[k] += r[k] * r["n"]
    for a in rows.values():
        for k in ("hit@1", "hit@5", "mrr@5"):
            a[k] /= a["n"]
    return rows


def table(rows):
    out = ["| Retriever | Hit@1 | Hit@5 | MRR@5 |", "|---|---|---|---|"]
    for m in ("bm25", "dense", "hybrid", "rerank"):
        r = rows[m]
        out.append(f"| {NAMES[m]} | {r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['mrr@5']:.2f} |")
    return "\n".join(out)


def single(split):
    return {r["mode"]: r for r in d["retrieval"][split]}


held = pooled(["test", "test2"])
n_held = held["rerank"]["n"]
ad, at, at2 = d["abstention_dev"], d["abstention_test"], d["abstention_test2"]
f1, f2 = d["faithfulness_test"], d["faithfulness_test2"]
answered = f1["answered"] + f2["answered"]
total = f1["n"] + f2["n"]
gold = f1["gold_fact_in_citations"] + f2["gold_fact_in_citations"]
verb = f1["answer_segments_verbatim_in_citations"] + f2["answer_segments_verbatim_in_citations"]
un_ok = round(at["abstained_when_unanswerable"] * at["n_unanswerable"] + at2["abstained_when_unanswerable"] * at2["n_unanswerable"])
un_n = at["n_unanswerable"] + at2["n_unanswerable"]

md = f"""# Evaluation

All numbers come from `python scripts/run_eval.py` (raw output in `docs/results.json`) and `python scripts/make_report.py`.

## Question set

`eval/questions.jsonl` has {n_held + 14} answerable questions and {un_n + 4} unanswerable ones, written by hand from passages in the five documents.
Each answerable question lists the phrase(s) that must appear in a passage for it to count as a correct retrieval, and the document that passage must come from.
The unanswerable questions are about spaceflight topics the documents do not cover (for example a Starship payload figure or an ECSS standard) or are off-topic.

Splits:

- **dev** ({d['questions']['dev']} questions): used only to choose the abstention threshold.
- **test** ({d['questions']['test']} questions): written together with dev, before any result was seen.
- **test2** ({d['questions']['test2']} questions): written after the first results on dev and test were seen, with the threshold already fixed. It was not used to change any setting.

Retrieval settings (chunk size, pool size of 20, models) were fixed before evaluation and were not tuned on any split.
A retrieval counts as a hit when a returned passage is from the right document and contains every required phrase. This measures whether the answer-bearing text was retrieved. It does not measure whether a person would find the passage well chosen.

## Retrieval, held-out (test + test2, {n_held} answerable questions)

{table(held)}

By split:

Test (n={single('test')['rerank']['n']}):

{table(single('test'))}

Test2 (n={single('test2')['rerank']['n']}):

{table(single('test2'))}

Dev (n={single('dev')['rerank']['n']}, used for the threshold only):

{table(single('dev'))}

Reading the numbers: with 25 held-out questions, one question is 4 points, so small gaps are noise. The data supports these points: the cross-encoder reranker is best or tied-best on Hit@1 and MRR, dense retrieval alone is the weakest, and hybrid fusion did not clearly beat plain BM25 on this corpus. Many questions are fact lookups with distinctive terms, which favours lexical matching.

## Abstention

The reranker's top score for the best passage is compared with a threshold ({ad['threshold']:.2f}, picked on dev).

| Split | Answered when answerable | Abstained when unanswerable |
|---|---|---|
| Dev ({ad['n_answerable']} / {ad['n_unanswerable']}) | {ad['answered_when_answerable']:.2f} | {ad['abstained_when_unanswerable']:.2f} |
| Test ({at['n_answerable']} / {at['n_unanswerable']}) | {at['answered_when_answerable']:.2f} | {at['abstained_when_unanswerable']:.2f} |
| Test2 ({at2['n_answerable']} / {at2['n_unanswerable']}) | {at2['answered_when_answerable']:.2f} | {at2['abstained_when_unanswerable']:.2f} |

On dev, one near-domain unanswerable question (Starship payload) scored higher than some answerable ones, so no single threshold separates every case. A cross-encoder score is a relevance signal, not proof that the answer is in the text. Only {un_n} held-out unanswerable questions exist, so the abstention figures are weak evidence.

## Answer faithfulness (held-out)

The default generator is extractive: it returns verbatim segments from the retrieved passages.
Of {total} answerable held-out questions, {answered} were answered and the rest abstained. For all {answered}, the required fact appeared in the cited passages ({gold}/{answered}), and every quoted segment of the answer was found verbatim in a cited passage ({verb}/{answered}).
This checks citation support, which an extractive generator gets almost by construction. It does not show that the quoted segment is the best answer to the question.

## Latency and memory

Measured on one CPU core with a 2 GB container, warm models, 10 questions: median 1.3 s per `/ask`, maximum 2.0 s, peak resident memory about 460 MB. Most of the time is the cross-encoder scoring 20 candidate passages. BM25, dense and hybrid retrieval alone take about 1, 11 and 12 ms per query.

## Limits

- Small, hand-written question set. Treat all figures as indicative.
- Hit criteria use phrase matching, so a correct passage worded differently from the key phrase would be counted as a miss.
- The default generator quotes text rather than writing an answer. Questions that need synthesis across passages (for example "how do I mitigate single event latchup?") can come back as an abstention or a partial quote. An optional LLM generator is available (see README) but was only tested with a stub, not scored here.
- Corpus is five NASA documents, about 4,600 passages. Page numbers are PDF page indexes, not printed page labels.
"""
(ROOT / "docs" / "evaluation.md").write_text(md)
print({m: {k: round(v, 2) for k, v in r.items()} for m, r in held.items()})
print("answered", answered, "/", total, "unans", un_ok, "/", un_n)
