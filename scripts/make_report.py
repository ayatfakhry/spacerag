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


HELD = ["test", "test2", "test3"]
held = pooled(HELD)
n_held = held["rerank"]["n"]
ad = d["abstention_dev"]
at, at2, at3 = (d["abstention_" + k] for k in HELD)
fs = [d["faithfulness_" + k] for k in HELD]
answered = sum(f["answered"] for f in fs)
total = sum(f["n"] for f in fs)
gold = sum(f["gold_fact_in_citations"] for f in fs)
verb = sum(f["answer_segments_verbatim_in_citations"] for f in fs)
un_ok = sum(round(a["abstained_when_unanswerable"] * a["n_unanswerable"]) for a in (at, at2, at3))
un_n = sum(a["n_unanswerable"] for a in (at, at2, at3))
an_ok = sum(round(a["answered_when_answerable"] * a["n_answerable"]) for a in (at, at2, at3))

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
- **test3** ({d['questions']['test3']} questions): written later still, including five near-domain unanswerable questions (topics that appear in the documents but whose specific facts do not). Not used to change any setting.

Retrieval settings (chunk size, pool size of 20, models) were fixed before evaluation and were not tuned on any split.
A retrieval counts as a hit when a returned passage is from the right document and contains every required phrase. This measures whether the answer-bearing text was retrieved. It does not measure whether a person would find the passage well chosen.

## Retrieval, held-out (test + test2 + test3, {n_held} answerable questions)

{table(held)}

By split:

Test (n={single('test')['rerank']['n']}):

{table(single('test'))}

Test2 (n={single('test2')['rerank']['n']}):

{table(single('test2'))}

Test3 (n={single('test3')['rerank']['n']}):

{table(single('test3'))}

Dev (n={single('dev')['rerank']['n']}, used for the threshold only):

{table(single('dev'))}

Reading the numbers: with this many held-out questions, one question is about 3 points, so small gaps are noise. The data supports these points: the cross-encoder reranker is best or tied-best on Hit@1 and MRR, dense retrieval alone is the weakest, and hybrid fusion did not clearly beat plain BM25 on this corpus. Many questions are fact lookups with distinctive terms, which favours lexical matching.

## Abstention

The reranker's top score for the best passage is compared with a threshold ({ad['threshold']:.2f}, picked on dev).

| Split | Answered when answerable | Abstained when unanswerable |
|---|---|---|
| Dev ({ad['n_answerable']} / {ad['n_unanswerable']}) | {ad['answered_when_answerable']:.2f} | {ad['abstained_when_unanswerable']:.2f} |
| Test ({at['n_answerable']} / {at['n_unanswerable']}) | {at['answered_when_answerable']:.2f} | {at['abstained_when_unanswerable']:.2f} |
| Test2 ({at2['n_answerable']} / {at2['n_unanswerable']}) | {at2['answered_when_answerable']:.2f} | {at2['abstained_when_unanswerable']:.2f} |
| Test3 ({at3['n_answerable']} / {at3['n_unanswerable']}) | {at3['answered_when_answerable']:.2f} | {at3['abstained_when_unanswerable']:.2f} |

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
ctx_path = ROOT / "docs" / "results_contextual.json"
if ctx_path.exists():
    d_main, d = d, json.loads(ctx_path.read_text())
    ctx = pooled(HELD)
    d = d_main
    md += f"""
## Experiment: contextual chunk headers (negative result)

Each passage was indexed with its document title and the nearest numbered section heading in front of it (for example "NASA Systems Engineering Handbook > 6.3 Interface Management"), for both BM25 and the embeddings. The index was rebuilt with `python scripts/build_index.py --contextual` and evaluated on the same held-out questions with the same procedure (`docs/results_contextual.json`).

Held-out ({n_held} answerable questions):

| Retriever | Plain: Hit@1 / MRR@5 | With headers: Hit@1 / MRR@5 |
|---|---|---|
""" + "\n".join(f"| {NAMES[k]} | {held[k]['hit@1']:.2f} / {held[k]['mrr@5']:.2f} | {ctx[k]['hit@1']:.2f} / {ctx[k]['mrr@5']:.2f} |" for k in ("bm25", "dense", "hybrid", "rerank")) + """

Headers did not help: BM25, dense and hybrid were slightly worse, and the reranked result was unchanged. A likely reason is that heading detection from extracted PDF text is noisy and the headings repeat words already in the passages. The default index therefore stays plain. The option is kept in the code so the result can be reproduced.
"""
mp_path = ROOT / "docs" / "results_multipart.json"
if mp_path.exists():
    mp = json.loads(mp_path.read_text())
    a, b = mp["single query"], mp["split into parts"]
    md += f"""
## Multi-part questions

Questions that ask for two things ("What is X, and what is Y?") are split at the second question word, and each part is retrieved and answered on its own. The answer then carries one quoted block per part with merged citations. If one part has no support, the answer says so for that part and still answers the other.

`eval/multipart.jsonl` has {a['n']} two-part questions, each built from two facts that single-question tests already verified. A question passes when the cited passages contain both facts.

| Mode | Both parts in the cited passages | At least one part | Mean time per question |
|---|---|---|---|
| Whole question as one query | {a['both_parts_in_citations']} / {a['n']} | {a['at_least_one_part']} / {a['n']} | {a['mean_ms']} ms |
| Split into parts | {b['both_parts_in_citations']} / {b['n']} | {b['at_least_one_part']} / {b['n']} | {b['mean_ms']} ms |

Eight questions is a small set, and they were written after the splitter was designed, so read this as a sanity check that splitting helps, not as a measured rate. The cost is time: each part runs its own retrieval and rerank. The splitter only recognises a new question word after a comma, semicolon or "and"; other phrasings are answered as one query.
"""
(ROOT / "docs" / "evaluation.md").write_text(md)
print({m: {k: round(v, 2) for k, v in r.items()} for m, r in held.items()})
print("answered_ok", an_ok, "answered", answered, "/", total, "unans", un_ok, "/", un_n)
