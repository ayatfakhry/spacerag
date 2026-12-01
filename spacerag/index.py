"""Retrievers: BM25, dense embeddings, reciprocal-rank fusion and a cross-encoder reranker."""
from __future__ import annotations

import math
import pathlib
from collections import Counter

import numpy as np

from .ingest import Chunk
from .text import tokenize

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BM25:
    """Okapi BM25 over a fixed list of texts (k1=1.5, b=0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_len = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.doc_len[i] = sum(counts.values())
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((i, tf))
        self.n = len(texts)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for i, tf in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


def top_k(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return sorted(idx.tolist(), key=lambda i: -scores[i])


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. Returns (index, fused score) sorted best first."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + w / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: -kv[1])


def _lean_session_options():
    """Make ONNX Runtime sessions release memory between calls.

    With variable-length inputs the default CPU arena grows with every new tensor shape, which exhausted a
    1 GB container after a few dozen queries. Disabling the arena and memory-pattern cache keeps RSS flat.
    """
    import onnxruntime as ort

    original = ort.SessionOptions

    class Lean(original):  # type: ignore[misc, valid-type]
        def __init__(self):
            super().__init__()
            self.enable_cpu_mem_arena = False
            self.enable_mem_pattern = False

    return ort, original, Lean


class _Lean:
    def __enter__(self):
        self.ort, self.original, lean = _lean_session_options()
        self.ort.SessionOptions = lean

    def __exit__(self, *exc):
        self.ort.SessionOptions = self.original


class Embedder:
    """Wraps fastembed's ONNX models so no GPU or torch is needed."""

    def __init__(self, model: str = EMBED_MODEL):
        from fastembed import TextEmbedding

        with _Lean():
            self.model = TextEmbedding(model)

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def encode_query(self, query: str) -> np.ndarray:
        vec = np.array(list(self.model.embed([QUERY_PREFIX + query]))[0], dtype=np.float32)
        return vec / np.linalg.norm(vec)


class Reranker:
    def __init__(self, model: str = RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        with _Lean():
            self.model = TextCrossEncoder(model)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts, batch_size=8)]


class HybridIndex:
    """Searchable corpus. Modes: bm25, dense, hybrid (RRF), rerank (hybrid then cross-encoder)."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None,
                 embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.indexed_text for c in chunks])
        self.embeddings = embeddings
        self._embedder = embedder
        self._reranker = reranker

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def search(self, query: str, *, k: int = 5, mode: str = "rerank", pool: int = 20) -> list[tuple[Chunk, float]]:
        if mode == "bm25":
            s = self.bm25.scores(query)
            return [(self.chunks[i], float(s[i])) for i in top_k(s, k)]
        if self.embeddings is None:
            raise RuntimeError("dense retrieval requested but no embeddings are loaded")
        d = self.embeddings @ self.embedder.encode_query(query)
        if mode == "dense":
            return [(self.chunks[i], float(d[i])) for i in top_k(d, k)]
        lexical = self.bm25.scores(query)
        fused = rrf([top_k(lexical, pool), top_k(d, pool)])
        if mode == "hybrid":
            return [(self.chunks[i], s) for i, s in fused[:k]]
        if mode != "rerank":
            raise ValueError(f"unknown mode {mode!r}")
        cands = [i for i, _ in fused[:pool]]
        scores = self.reranker.score(query, [self.chunks[i].text for i in cands])
        order = sorted(zip(cands, scores), key=lambda t: -t[1])[:k]
        return [(self.chunks[i], s) for i, s in order]

    def save_embeddings(self, path: pathlib.Path) -> None:
        np.save(path, self.embeddings)
