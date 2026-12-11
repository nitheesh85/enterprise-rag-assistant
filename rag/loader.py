"""Load policy documents and split them into section-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^#{1,3}\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    text: str


def load_documents(folder: str | Path) -> dict[str, str]:
    """Return {file name: text} for every .md and .txt file under folder."""
    docs: dict[str, str] = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs[path.name] = path.read_text(encoding="utf-8")
    return docs


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """Split a document into (heading, lines). Bullets lose their marker."""
    sections: list[tuple[str, list[str]]] = []
    heading, lines = "Introduction", []
    for raw in text.splitlines():
        match = _HEADING.match(raw.strip())
        if match:
            if lines:
                sections.append((heading, lines))
            heading, lines = match.group(1).strip(), []
            continue
        line = raw.strip().lstrip("-*").strip()
        if line:
            lines.append(line)
    if lines:
        sections.append((heading, lines))
    return sections


def chunk_document(
    source: str, text: str, max_words: int = 60, overlap_lines: int = 1
) -> list[Chunk]:
    """Pack lines of each section into chunks of at most max_words.

    Chunks never cross a heading, so every chunk keeps its section title for
    citations. The last overlap_lines lines are repeated at the start of the
    next chunk so an answer split across a boundary is still retrievable.
    """
    chunks: list[Chunk] = []

    def emit(heading: str, lines: list[str]) -> None:
        chunks.append(Chunk(f"{source}#{len(chunks)}", source, heading, "\n".join(lines)))

    for heading, lines in _sections(text):
        current: list[str] = []
        count = 0
        for line in lines:
            words = len(line.split())
            if current and count + words > max_words:
                emit(heading, current)
                current = current[-overlap_lines:] if overlap_lines else []
                count = sum(len(item.split()) for item in current)
            current.append(line)
            count += words
        if current:
            emit(heading, current)
    return chunks


def load_chunks(folder: str | Path, **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in load_documents(folder).items():
        for chunk in chunk_document(source, text, **kwargs):
            chunks.append(Chunk(f"{source}#{len(chunks)}", chunk.source, chunk.section, chunk.text))
    return chunks
