"""Command line: `python -m spacerag.cli ask "question"`."""
import argparse
import json
import os
import pathlib

import numpy as np

from .answer import DEFAULT_ABSTAIN_THRESHOLD, Assistant, LLMClient
from .index import HybridIndex
from .ingest import load_chunks

BUILD = pathlib.Path(os.environ.get("SPACERAG_BUILD_DIR", pathlib.Path(__file__).resolve().parent.parent / "build"))


def main() -> None:
    ap = argparse.ArgumentParser(prog="spacerag")
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    a = Assistant(HybridIndex(load_chunks(BUILD / "chunks.jsonl"), np.load(BUILD / "embeddings.npy")),
                  threshold=float(os.environ.get("SPACERAG_ABSTAIN_THRESHOLD", DEFAULT_ABSTAIN_THRESHOLD)),
                  llm=LLMClient.from_env())
    ans = a.ask(args.question)
    if args.json:
        print(json.dumps({"answer": ans.answer, "abstained": ans.abstained,
                          "citations": [c.__dict__ for c in ans.citations], "timings_ms": ans.timings_ms}, indent=2))
        return
    print(ans.answer)
    for c in ans.citations:
        print(f"  [{c.n}] {c.doc_title}, PDF page {c.page} (score {c.score})")


if __name__ == "__main__":
    main()
