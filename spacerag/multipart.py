"""Split a question that asks for two things into sub-questions, so each part gets its own retrieval."""
from __future__ import annotations

import re

_WH = r"(?:what|how|why|which|when|where|who|does|do|is|are|can|should)"

# "..., and what ..." / "; how ..." / " and also how ..." where a second question word starts a new clause
_SPLIT = re.compile(rf"\s*(?:,\s*(?:and\s+)?|;\s*|\s+and\s+(?:also\s+)?)(?={_WH}\b)", re.I)


def split_question(question: str, max_parts: int = 3) -> list[str]:
    """Return the sub-questions of `question`, or [question] when it is a single question.

    Each part must be at least four words, so phrases like "what is X and how" never split into fragments.
    A shared opening is not inferred: parts are used as written, which is why splitting only happens at a
    new question word.
    """
    text = question.strip()
    # Several question marks: split on them first.
    pieces = [p.strip() + "?" for p in re.split(r"\?\s+", text.rstrip("?")) if p.strip()] if text.count("?") > 1 else [text]
    parts: list[str] = []
    for piece in pieces:
        parts.extend(s.strip(" ,;") for s in _SPLIT.split(piece.rstrip("?")) if s.strip(" ,;"))
    if len(parts) < 2 or any(len(p.split()) < 4 for p in parts):
        return [question.strip()]
    parts = parts[:max_parts]
    return [p[0].upper() + p[1:] + "?" for p in parts]
