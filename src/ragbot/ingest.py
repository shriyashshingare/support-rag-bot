"""Load documents and split them into overlapping, heading-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Chunk:
    source: str
    section: str
    text: str


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, source: str, max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    """Split on markdown headings first, then pack paragraphs up to max_chars."""
    chunks: list[Chunk] = []
    section = "Introduction"
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(Chunk(source, section, buf.strip()))
        buf = buf[-overlap:] if overlap and len(buf) > overlap else ""

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if m := re.match(r"^#{1,6}\s+(.*)", block):
            if buf.strip():
                chunks.append(Chunk(source, section, buf.strip()))
            buf = ""
            section = m.group(1).strip()
            rest = block[m.end():].strip()
            if rest:
                buf = rest + "\n\n"
            continue
        while len(block) > max_chars:  # hard-split very long paragraphs
            buf += block[:max_chars]
            block = block[max_chars:]
            flush()
        if len(buf) + len(block) > max_chars:
            flush()
        buf += block + "\n\n"
    if buf.strip():
        chunks.append(Chunk(source, section, buf.strip()))
    return chunks


def load_directory(directory: Path) -> list[Chunk]:
    out: list[Chunk] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() in SUPPORTED and path.is_file():
            out.extend(chunk_text(load_text(path), path.name))
    return out
