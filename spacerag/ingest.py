"""PDF to page text to overlapping chunks that remember their document and page."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
from dataclasses import asdict, dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int  # 1-based PDF page index
    text: str
    context: str = ""  # "document title > nearest section heading", used only for indexing

    @property
    def indexed_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


def extract_pages(pdf: pathlib.Path) -> list[str]:
    """Return one string per PDF page using poppler's pdftotext (reading order)."""
    out = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(pdf), "-"],
        check=True, capture_output=True, text=True,
    ).stdout
    pages = out.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def clean_page(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return text


def is_low_value(text: str) -> bool:
    """Skip tables of contents, dot leaders and near-empty pages."""
    words = text.split()
    if len(words) < 25:
        return True
    leaders = len(re.findall(r"\.{5,}", text))
    return leaders > 8


def chunk_page(text: str, *, target_words: int = 170, overlap_words: int = 40) -> list[str]:
    """Pack paragraphs into chunks of about target_words, with word overlap between neighbours."""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    words: list[str] = []
    for p in paras:
        if p:
            words.extend(p.split())
    if len(words) <= target_words * 1.3:
        return [" ".join(words)] if len(words) >= 25 else []
    chunks, start = [], 0
    step = target_words - overlap_words
    while start < len(words):
        piece = words[start : start + target_words]
        if len(piece) >= 25:
            chunks.append(" ".join(piece))
        if start + target_words >= len(words):
            break
        start += step
    return chunks


_HEADING = re.compile(r"^(?:Appendix [A-Z]\b[:.]?|\d{1,2}(?:\.\d{1,2}){0,3}\.?)\s+[A-Z][^.!?]{3,90}$")


def last_heading(raw_page: str, current: str) -> str:
    """Return the last numbered section heading on the page (for example '4.3 Verification'), else current."""
    for line in raw_page.splitlines():
        line = line.strip()
        if _HEADING.match(line) and not re.search(r"\.{4,}|\d\s*$", line):
            lead = re.match(r"\d{1,2}", line)
            if lead is None or int(lead.group()) <= 15:  # rejects table values like "62.5 DMIPS"
                current = line
    return current


def build_chunks(manifest_path: pathlib.Path, raw_dir: pathlib.Path, contextual: bool = False) -> list[Chunk]:
    manifest = json.loads(manifest_path.read_text())
    chunks: list[Chunk] = []
    for doc in manifest["documents"]:
        pdf = raw_dir / doc["file"]
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} missing; run scripts/fetch_corpus.py")
        heading = ""
        for page_no, raw in enumerate(extract_pages(pdf), start=1):
            heading = last_heading(raw, heading)
            ctx = f"{doc['title']} > {heading}" if contextual and heading else (doc["title"] if contextual else "")
            page = clean_page(raw)
            if is_low_value(page):
                continue
            for i, piece in enumerate(chunk_page(page)):
                chunks.append(Chunk(f"{doc['id']}:p{page_no}:{i}", doc["id"], doc["title"], page_no, piece, ctx))
    return chunks


def save_chunks(chunks: list[Chunk], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: pathlib.Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]
