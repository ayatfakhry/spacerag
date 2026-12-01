"""Tokenisation shared by the lexical and semantic retrievers."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could do does did for from had has have
    how if in into is it its of on or such than that the their then there these they this
    to was were what when where which while who whom why will with would should may might
    must shall also not no per via""".split()
)


def stem(token: str) -> str:
    """Very small suffix stripper: enough to merge plurals and common verb forms."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            base = token[: -len(suffix)]
            return base + "y" if suffix in ("ies", "ied") else base
    return token


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        parts = raw.split("-") if "-" in raw else [raw]
        for tok in [raw] + parts if len(parts) > 1 else parts:
            if not keep_stopwords and tok in STOPWORDS:
                continue
            out.append(stem(tok))
    return out


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])", flat)
    return [p.strip() for p in pieces if len(p.strip()) > 20]
