"""Answer composition: grounded extractive answers with citations, abstention, optional LLM synthesis."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

from .index import HybridIndex
from .multipart import split_question
from .text import split_sentences

# Cross-encoder logit below which the best passage is treated as unrelated to the question.
# Chosen on the dev split of eval/questions.jsonl (see eval/README in docs/evaluation.md).
DEFAULT_ABSTAIN_THRESHOLD = 3.07


@dataclass
class Citation:
    n: int
    doc_id: str
    doc_title: str
    page: int
    score: float
    excerpt: str


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    generator: str = "extractive"


class LLMClient:
    """Minimal chat-completions-compatible chat client (any server exposing /v1/chat/completions)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url, self.api_key, self.model, self.timeout = base_url.rstrip("/"), api_key, model, timeout

    @classmethod
    def from_env(cls) -> "LLMClient | None":
        base, model = os.environ.get("SPACERAG_LLM_BASE_URL"), os.environ.get("SPACERAG_LLM_MODEL")
        if not (base and model):
            return None
        return cls(base, os.environ.get("SPACERAG_LLM_API_KEY", ""), model)

    def complete(self, system: str, user: str) -> str:
        import json
        import urllib.request

        body = json.dumps({
            "model": self.model, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]


SYSTEM_PROMPT = (
    "You answer questions about NASA technical documents using ONLY the numbered passages provided. "
    "Cite every claim with the passage number in square brackets, like [1]. "
    "If the passages do not contain the answer, reply exactly: INSUFFICIENT EVIDENCE."
)


def _windows(sentence: str, size: int = 40, stride: int = 20) -> list[str]:
    """Tables and lists extract as one very long 'sentence'; score fixed word windows instead."""
    words = sentence.split()
    if len(words) <= size + 10:
        return [sentence]
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - size + stride, stride)]


def _overlap(a: str, b: str) -> float:
    """Share of the smaller word set that also appears in the other (catches overlapping chunks)."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def valid_citations(text: str, n_passages: int) -> bool:
    """A generated answer is accepted only if it cites at least one passage and cites nothing that does not exist."""
    refs = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    return bool(refs) and all(1 <= r <= n_passages for r in refs)


class Assistant:
    def __init__(self, index: HybridIndex, *, threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
                 llm: LLMClient | None = None, top_k: int = 4):
        self.index, self.threshold, self.llm, self.top_k = index, threshold, llm, top_k

    def _best_sentences(self, question: str, texts: list[str], n: int = 2) -> list[str]:
        """Pick up to n passages of text, at most one window per source sentence so the answer
        is made of contiguous quotations from the documents."""
        sentences: list[str] = []
        origin: list[int] = []  # parent-sentence id of each window
        k = -1
        for t in texts:
            for sent in split_sentences(t):
                k += 1
                for w in _windows(sent):
                    sentences.append(w)
                    origin.append(k)
        if not sentences:
            return []
        scores = self.index.reranker.score(question, sentences)
        chosen, seen = [], set()
        for _, i in sorted(zip(scores, range(len(sentences))), reverse=True):
            if origin[i] in seen or any(_overlap(sentences[i], sentences[j]) > 0.6 for j in chosen):
                continue
            seen.add(origin[i])
            chosen.append(i)
            if len(chosen) == n:
                break
        return [sentences[i] for i in sorted(chosen)]

    def ask(self, question: str) -> Answer:
        """Answer a question. A question with several parts is answered part by part."""
        parts = split_question(question)
        if len(parts) == 1:
            return self._ask_one(question)
        t0 = time.perf_counter()
        answers = [self._ask_one(p) for p in parts]
        supported = [(p, a) for p, a in zip(parts, answers) if not a.abstained]
        if not supported:
            return Answer(question, answers[0].answer, True, [], {"total": (time.perf_counter() - t0) * 1000})
        citations: list[Citation] = []
        lines: list[str] = []
        for p, a in zip(parts, answers):
            if a.abstained:
                lines.append(f"{p} The indexed documents do not contain enough evidence for this part.")
                continue
            offset = len(citations)
            body = re.sub(r"\[(\d+)\]", lambda m: f"[{int(m.group(1)) + offset}]", a.answer)
            for c in a.citations:
                citations.append(Citation(c.n + offset, c.doc_id, c.doc_title, c.page, c.score, c.excerpt))
            lines.append(f"{p} {body}")
        total = (time.perf_counter() - t0) * 1000
        return Answer(question, "\n\n".join(lines), False, citations,
                      {"retrieval": sum(a.timings_ms.get("retrieval", 0) for a in answers), "total": total},
                      answers[0].generator)

    def _ask_one(self, question: str) -> Answer:
        t0 = time.perf_counter()
        hits = self.index.search(question, k=self.top_k, mode="rerank")
        t1 = time.perf_counter()
        timings = {"retrieval": (t1 - t0) * 1000}
        if not hits or hits[0][1] < self.threshold:
            timings["total"] = (time.perf_counter() - t0) * 1000
            return Answer(question, "The indexed documents do not contain enough evidence to answer this question.",
                          True, [], timings)
        citations = [
            Citation(i + 1, c.doc_id, c.doc_title, c.page, round(s, 3), c.text[:400])
            for i, (c, s) in enumerate(hits)
        ]
        generator, text = "extractive", None
        if self.llm is not None:
            passages = "\n\n".join(f"[{i + 1}] ({c.doc_title}, PDF page {c.page}) {c.text}" for i, (c, _) in enumerate(hits))
            try:
                out = self.llm.complete(SYSTEM_PROMPT, f"Passages:\n{passages}\n\nQuestion: {question}")
                if "INSUFFICIENT EVIDENCE" in out:
                    timings["total"] = (time.perf_counter() - t0) * 1000
                    return Answer(question, "The indexed documents do not contain enough evidence to answer this question.",
                                  True, [], timings, "llm")
                if valid_citations(out, len(hits)):
                    generator, text = "llm", out.strip()
            except Exception:  # network or server error: fall back to the extractive answer
                pass
        if text is None:
            sents = self._best_sentences(question, [c.text for c, _ in hits[:3]])
            text = " \u2026 ".join(sents)  # segments are verbatim quotations
            text += " " + "".join(f"[{c.n}]" for c in citations[:2])
        timings["total"] = (time.perf_counter() - t0) * 1000
        return Answer(question, text, False, citations, timings, generator)
