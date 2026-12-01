"""FastAPI service: /ask, /search, /health. Every request is logged as one JSON line with latency."""
from __future__ import annotations

import json
import logging
import os
import pathlib
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .answer import DEFAULT_ABSTAIN_THRESHOLD, Assistant, LLMClient
from .index import HybridIndex
from .ingest import load_chunks

log = logging.getLogger("spacerag")
BUILD = pathlib.Path(os.environ.get("SPACERAG_BUILD_DIR", pathlib.Path(__file__).resolve().parent.parent / "build"))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(5, ge=1, le=20)
    mode: str = Field("rerank", pattern="^(bm25|dense|hybrid|rerank)$")


def create_app(assistant: Assistant | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if assistant is not None:
            app.state.assistant = assistant
        else:
            chunks = load_chunks(BUILD / "chunks.jsonl")
            emb = np.load(BUILD / "embeddings.npy")
            threshold = float(os.environ.get("SPACERAG_ABSTAIN_THRESHOLD", DEFAULT_ABSTAIN_THRESHOLD))
            app.state.assistant = Assistant(HybridIndex(chunks, emb), threshold=threshold, llm=LLMClient.from_env())
        yield

    app = FastAPI(title="spacerag", version=__version__, lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(pathlib.Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        a: Assistant = app.state.assistant
        return {"status": "ok", "version": __version__, "chunks": len(a.index.chunks),
                "generator": "llm" if a.llm else "extractive"}

    @app.post("/ask")
    def ask(req: AskRequest):
        t0 = time.perf_counter()
        ans = app.state.assistant.ask(req.question)
        log.info(json.dumps({"event": "ask", "ms": round((time.perf_counter() - t0) * 1000, 1),
                             "abstained": ans.abstained, "generator": ans.generator,
                             "top_score": ans.citations[0].score if ans.citations else None}))
        return {"question": ans.question, "answer": ans.answer, "abstained": ans.abstained,
                "generator": ans.generator, "timings_ms": {k: round(v, 1) for k, v in ans.timings_ms.items()},
                "citations": [c.__dict__ for c in ans.citations]}

    @app.post("/search")
    def search(req: SearchRequest):
        try:
            hits = app.state.assistant.index.search(req.query, k=req.k, mode=req.mode)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))
        return [{"doc_id": c.doc_id, "doc_title": c.doc_title, "page": c.page, "score": round(s, 4),
                 "text": c.text} for c, s in hits]

    return app


app = create_app() if os.environ.get("SPACERAG_EAGER") else None
