"""Compare answering two-part questions as one query against splitting them into sub-questions."""
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spacerag import answer as answer_mod  # noqa: E402
from spacerag.answer import Assistant  # noqa: E402
from spacerag.evaluate import norm  # noqa: E402
from spacerag.index import HybridIndex  # noqa: E402
from spacerag.ingest import load_chunks  # noqa: E402


def covered(index, ans, gold):
    texts = []
    for c in ans.citations:
        for ch in index.chunks:
            if ch.doc_id == c.doc_id and ch.page == c.page and ch.text.startswith(c.excerpt[:80]):
                texts.append(norm(ch.text))
                break
    return [any(all(m in t for m in g["must"]) for t in texts) for g in gold]


def main() -> None:
    index = HybridIndex(load_chunks(ROOT / "build" / "chunks.jsonl"), np.load(ROOT / "build" / "embeddings.npy"))
    qs = [json.loads(line) for line in (ROOT / "eval" / "multipart.jsonl").read_text().splitlines() if line.strip()]
    threshold = json.loads((ROOT / "docs" / "results.json").read_text())["abstention_dev"]["threshold"]
    results = {}
    for name, splitter in (("single query", lambda q: [q]), ("split into parts", answer_mod.split_question)):
        answer_mod.split_question = splitter
        a = Assistant(index, threshold=threshold)
        both = one = 0
        total_ms = 0.0
        for q in qs:
            ans = a.ask(q["q"])
            total_ms += ans.timings_ms.get("total", 0)
            c = covered(index, ans, q["gold"])
            both += all(c)
            one += any(c)
        results[name] = {"n": len(qs), "both_parts_in_citations": both, "at_least_one_part": one,
                         "mean_ms": round(total_ms / len(qs))}
        print(name, results[name], flush=True)
    (ROOT / "docs" / "results_multipart.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
