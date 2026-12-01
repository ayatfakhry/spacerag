"""Run the full evaluation and write docs/results.json and docs/results.md."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spacerag.answer import Assistant  # noqa: E402
from spacerag.evaluate import (abstention_metrics, answer_faithfulness, best_scores,  # noqa: E402
                               load_questions, pick_threshold, retrieval_metrics)
from spacerag.index import HybridIndex  # noqa: E402
from spacerag.ingest import load_chunks  # noqa: E402


import os

BUILD = ROOT / os.environ.get("SPACERAG_BUILD_NAME", "build")
CACHE = BUILD / "eval_cache.json"


def cached_search(index: HybridIndex):
    """Memoise search results on disk so an interrupted run resumes; results are deterministic."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    by_id = {(c.doc_id, c.page, c.text[:60]): c for c in index.chunks}
    original = index.search
    ident = {id(c): i for i, c in enumerate(index.chunks)}

    def search(query, *, k=5, mode="rerank", pool=20):
        key = f"{mode}|{query}"
        if key not in cache:
            res = original(query, k=max(k, 5), mode=mode, pool=pool)
            cache[key] = [[ident[id(c)], s] for c, s in res]
            CACHE.write_text(json.dumps(cache))
        return [(index.chunks[i], s) for i, s in cache[key][:k]]

    index.search = search


def main() -> None:
    chunks = load_chunks(BUILD / "chunks.jsonl")
    index = HybridIndex(chunks, np.load(BUILD / "embeddings.npy"))
    cached_search(index)
    qs = load_questions(ROOT / "eval" / "questions.jsonl")
    dev = [q for q in qs if q["split"] == "dev"]
    test = [q for q in qs if q["split"] == "test"]
    test2 = [q for q in qs if q["split"] == "test2"]
    test3 = [q for q in qs if q["split"] == "test3"]
    out = {"questions": {"dev": len(dev), "test": len(test), "test2": len(test2), "test3": len(test3)}, "retrieval": {}}
    for split_name, split in (("dev", dev), ("test", test), ("test2", test2), ("test3", test3)):
        out["retrieval"][split_name] = [retrieval_metrics(index, split, m) for m in ("bm25", "dense", "hybrid", "rerank")]
    threshold = pick_threshold(best_scores(index, dev))
    out["abstention_dev"] = abstention_metrics(best_scores(index, dev), threshold)
    out["abstention_test"] = abstention_metrics(best_scores(index, test), threshold)
    out["abstention_test2"] = abstention_metrics(best_scores(index, test2), threshold)
    out["abstention_test3"] = abstention_metrics(best_scores(index, test3), threshold)
    assistant = Assistant(index, threshold=threshold)
    out["faithfulness_test"] = answer_faithfulness(assistant, test)
    out["faithfulness_test2"] = answer_faithfulness(assistant, test2)
    out["faithfulness_test3"] = answer_faithfulness(assistant, test3)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / os.environ.get("SPACERAG_RESULTS", "results.json")).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
