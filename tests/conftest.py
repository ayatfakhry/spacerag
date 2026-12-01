import zlib

import numpy as np
import pytest

from spacerag.index import HybridIndex
from spacerag.ingest import Chunk

TEXTS = [
    ("sehb", "Verification testing relates back to the approved requirements set and shows that a system meets its allocated requirements."),
    ("sehb", "Validation relates back to the ConOps document and is conducted under realistic conditions on the end product."),
    ("soa", "Star trackers provide 8 arcsec pointing knowledge. Sun sensors have 0.1 degree accuracy. Reaction wheels store momentum."),
    ("eee", "Single Event Latchup is a destructive effect caused by a single ionized particle in a CMOS device."),
]


class StubEmbedder:
    """Deterministic bag-of-hash embedder so tests need no model download."""

    def encode_query(self, q):
        return self.vec(q)

    @staticmethod
    def vec(text, dim=512):
        # zlib.crc32 is stable across processes; Python's hash() is randomized
        # per process, which made the dense-mode tests flaky.
        v = np.zeros(dim, dtype=np.float32)
        for w in text.lower().split():
            v[zlib.crc32(w.strip(".,?").encode()) % dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v


class StubReranker:
    def score(self, query, texts):
        q = set(query.lower().replace("?", "").split())
        return [float(len(q & set(t.lower().replace(".", "").split()))) for t in texts]


@pytest.fixture
def chunks():
    return [Chunk(f"{d}:p{i}:0", d, d.upper(), i + 1, t) for i, (d, t) in enumerate(TEXTS)]


@pytest.fixture
def index(chunks):
    emb = np.stack([StubEmbedder.vec(c.text) for c in chunks])
    return HybridIndex(chunks, emb, embedder=StubEmbedder(), reranker=StubReranker())
