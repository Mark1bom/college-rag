"""Chunking с учётом абзацев, кода и таблиц. Размер и overlap настраиваются."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.types import Page

_SENT = re.compile(r"(?<=[.!?;])\s+")


@dataclass
class Chunk:
    text: str
    document_id: str
    document_title: str
    page: int | None
    chunk_id: str
    source_url: str = ""
    filename: str = ""
    organization: str = ""
    document_date: str = ""
    category: str = "other"

    def payload(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_title": self.document_title,
            "filename": self.filename,
            "source_url": self.source_url,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "document_date": self.document_date,
            "organization": self.organization,
            "category": self.category,
        }


def _blocks(text: str) -> list[tuple[str, bool]]:
    """Делит текст на блоки; (блок, атомарный). Код (```) и таблицы (| ... |) не режем."""
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_code = False
    in_table = False

    def flush(atomic: bool = False):
        if buf:
            blocks.append(("\n".join(buf).strip("\n"), atomic))
            buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                flush()
                in_code = True
                buf.append(line)
            else:
                buf.append(line)
                in_code = False
                flush(atomic=True)
            continue
        if in_code:
            buf.append(line)
            continue
        is_table = stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2
        if is_table:
            if not in_table:
                flush()
                in_table = True
            buf.append(line)
            continue
        if in_table:
            flush(atomic=True)
            in_table = False
        if not stripped:
            flush()
        else:
            buf.append(line)
    flush(atomic=in_code or in_table)
    return [(b, a) for b, a in blocks if b.strip()]


def _split_long(block: str, size: int) -> list[str]:
    parts, cur = [], ""
    for sent in _SENT.split(block):
        while len(sent) > size:  # предложение длиннее chunk: режем по словам
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if cur and len(cur) + 1 + len(sent) > size:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) - 1 else tail


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if size <= 0:
        raise ValueError("chunk_size должен быть > 0")
    overlap = max(0, min(overlap, size // 2))
    pieces: list[tuple[str, bool]] = []
    for block, atomic in _blocks(text):
        if len(block) <= size or atomic:
            pieces.append((block, atomic))
        else:
            pieces.extend((p, False) for p in _split_long(block, size))

    chunks: list[str] = []
    cur = ""
    for piece, atomic in pieces:
        if atomic and len(piece) > size:  # огромный код/таблица: отдельный chunk целиком
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece)
            continue
        candidate = f"{cur}\n\n{piece}" if cur else piece
        if cur and len(candidate) > size:
            chunks.append(cur)
            cur = f"{_tail(cur, overlap)}\n\n{piece}".strip() if not atomic else piece
            if len(cur) > size and not atomic:
                cur = piece
        else:
            cur = candidate
    if cur.strip():
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


def chunk_pages(pages: list[Page], *, document_id: str, document_title: str, size: int = 800,
                overlap: int = 150, source_url: str = "", filename: str = "", organization: str = "",
                document_date: str = "", category: str = "other") -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for n, text in enumerate(split_text(page.text, size, overlap), start=1):
            label = page.page if page.page is not None else 0
            chunks.append(Chunk(
                text=text, document_id=document_id, document_title=document_title, page=page.page,
                chunk_id=f"{document_id}-p{label}-{n}", source_url=source_url, filename=filename,
                organization=organization, document_date=document_date, category=category,
            ))
    return chunks
