"""Offline evaluation: retrieval quality per mode, abstention behaviour and answer faithfulness."""
from __future__ import annotations

import json
import pathlib
import re
import statistics
import time

from .index import HybridIndex


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def load_questions(path: pathlib.Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def is_gold(chunk_text: str, doc_id: str, q: dict) -> bool:
    return q["doc"] == doc_id and all(m in norm(chunk_text) for m in q["must"])


def retrieval_metrics(index: HybridIndex, questions: list[dict], mode: str, k: int = 5) -> dict:
    """Hit@1, Hit@k and MRR@k over answerable questions. A hit is a chunk from the right document
    that contains every required phrase for that question."""
    hits1 = hitsk = 0
    rr: list[float] = []
    latencies: list[float] = []
    answerable = [q for q in questions if q["doc"]]
    for q in answerable:
        t0 = time.perf_counter()
        res = index.search(q["q"], k=k, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)
        rank = next((i + 1 for i, (c, _) in enumerate(res) if is_gold(c.text, c.doc_id, q)), None)
        hits1 += rank == 1
        hitsk += rank is not None
        rr.append(1 / rank if rank else 0.0)
    n = len(answerable)
    return {"mode": mode, "n": n, "hit@1": hits1 / n, f"hit@{k}": hitsk / n, f"mrr@{k}": statistics.mean(rr),
            "median_ms": statistics.median(latencies)}


def best_scores(index: HybridIndex, questions: list[dict]) -> list[tuple[float, bool]]:
    """(top reranker score, is_answerable) for each question."""
    return [(index.search(q["q"], k=1, mode="rerank")[0][1], bool(q["doc"])) for q in questions]


def pick_threshold(scored: list[tuple[float, bool]]) -> float:
    """Threshold with the best plain accuracy of answer-vs-abstain on the given questions.
    Candidates are midpoints between adjacent scores; ties go to the higher threshold (abstain when unsure)."""
    values = sorted({s for s, _ in scored})
    cands = [(a + b) / 2 for a, b in zip(values, values[1:])]
    best_t, best_acc = cands[0], -1.0
    for t in cands:
        acc = sum((s >= t) == ans for s, ans in scored) / len(scored)
        if acc >= best_acc:
            best_t, best_acc = t, acc
    return best_t


def abstention_metrics(scored: list[tuple[float, bool]], threshold: float) -> dict:
    pos = [s for s, a in scored if a]
    neg = [s for s, a in scored if not a]
    return {"threshold": threshold,
            "answered_when_answerable": sum(s >= threshold for s in pos) / len(pos),
            "abstained_when_unanswerable": sum(s < threshold for s in neg) / len(neg),
            "n_answerable": len(pos), "n_unanswerable": len(neg)}


def answer_faithfulness(assistant, questions: list[dict]) -> dict:
    """For answerable questions that were answered: does the cited text contain the gold phrase,
    and is every quoted segment of the answer found verbatim in one of the cited passages (extractive generator)."""
    answered = supported = verbatim = total = 0
    for q in [x for x in questions if x["doc"]]:
        total += 1
        ans = assistant.ask(q["q"])
        if ans.abstained:
            continue
        answered += 1
        if any(is_gold(_full(assistant, c), c.doc_id, q) for c in ans.citations):
            supported += 1
        body = re.sub(r"\[\d+\]", "", ans.answer)
        sentences = [s.strip() for s in body.split(" \u2026 ") if s.strip()]
        texts = [norm(_full(assistant, c)) for c in ans.citations]
        verbatim += all(any(norm(s) in t for t in texts) for s in sentences) if sentences else 0
    return {"n": total, "answered": answered, "gold_fact_in_citations": supported, "answer_segments_verbatim_in_citations": verbatim}


def _full(assistant, citation) -> str:
    for c in assistant.index.chunks:
        if c.doc_id == citation.doc_id and c.page == citation.page and c.text.startswith(citation.excerpt[:80]):
            return c.text
    return citation.excerpt
