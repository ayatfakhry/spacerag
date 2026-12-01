"""Extract, chunk and embed the corpus. Writes build/chunks.jsonl and build/embeddings.npy."""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spacerag.index import Embedder  # noqa: E402
from spacerag.ingest import build_chunks, save_chunks  # noqa: E402


def main() -> None:
    start = time.time()
    contextual = "--contextual" in sys.argv
    chunks = build_chunks(ROOT / "corpus" / "manifest.json", ROOT / "corpus" / "raw", contextual=contextual)
    build = ROOT / ("build_ctx" if contextual else "build")
    save_chunks(chunks, build / "chunks.jsonl")
    print(f"{len(chunks)} chunks in {time.time() - start:.0f}s; embedding...")
    embedder = Embedder()
    parts = build / "parts"
    parts.mkdir(exist_ok=True)
    size = 500  # resumable: finished slices are kept if the run is interrupted
    for n, lo in enumerate(range(0, len(chunks), size)):
        part = parts / f"{n:04d}.npy"
        if not part.exists():
            np.save(part, embedder.encode_passages([c.indexed_text for c in chunks[lo : lo + size]]))
            print(f"slice {n} done ({time.time() - start:.0f}s)", flush=True)
    emb = np.concatenate([np.load(f) for f in sorted(parts.glob("*.npy"))])
    assert len(emb) == len(chunks)
    np.save(build / "embeddings.npy", emb)
    print(f"done in {time.time() - start:.0f}s, embeddings {emb.shape}")


if __name__ == "__main__":
    main()
