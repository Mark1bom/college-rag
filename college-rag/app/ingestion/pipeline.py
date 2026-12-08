"""Индексация: файл -> страницы -> chunks -> векторы -> Qdrant + SQLite."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from app.config import Settings
from app.ingestion.docx_loader import DOCXLoader
from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_loader import MarkdownLoader, TXTLoader
from app.rag.chunking import chunk_pages
from app.rag.text_utils import normalize_ru

log = logging.getLogger("app.ingestion")
LOADERS = {".pdf": PDFLoader(), ".docx": DOCXLoader(), ".txt": TXTLoader(), ".md": MarkdownLoader()}
BATCH = 32


def guess_category(name: str) -> str:
    n = name.lower()
    if "практик" in n or "practice" in n:
        return "practice"
    if re.search(r"методич|указани|guideline", n):
        return "methodical"
    if re.search(r"положени|regulation", n):
        return "regulations"
    if re.search(r"учебн\w* план|curriculum", n):
        return "curriculum"
    return "other"


def load_sources(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        return {item["filename"]: item for item in json.loads(path.read_text(encoding="utf-8"))}
    except (ValueError, KeyError) as exc:
        log.error("sources.json повреждён: %s", exc)
        return {}


def ingest_directory(settings: Settings, store, embedder, bm25, repo, docs_dir: Path, sources_path: Path,
                     recreate: bool = False) -> dict:
    store.ensure_collection(recreate=recreate)
    sources = load_sources(sources_path)
    stats = {"files": 0, "chunks": 0, "skipped": [], "errors": []}
    seen_hashes: set[str] = set()

    for path in sorted(docs_dir.glob("*")):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None or not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            stats["skipped"].append(f"{path.name}: дубликат")
            continue
        seen_hashes.add(digest)
        try:
            pages = loader.load(path)
        except Exception as exc:  # битый файл не должен останавливать индексацию
            log.error("Не удалось прочитать %s: %s", path.name, exc)
            stats["errors"].append(f"{path.name}: {exc}")
            continue
        if not pages:
            stats["skipped"].append(f"{path.name}: нет читаемого текста (скан?)")
            continue

        meta = sources.get(path.name, {})
        title = meta.get("title") or path.stem
        document_id = hashlib.sha1(path.name.encode()).hexdigest()[:12]
        chunks = chunk_pages(
            pages, document_id=document_id, document_title=title, size=settings.chunk_size,
            overlap=settings.chunk_overlap, source_url=meta.get("url") or "", filename=path.name,
            organization=meta.get("organization") or "", document_date=meta.get("date") or "",
            category=meta.get("category") or guess_category(f"{path.name} {title}"),
        )
        store.delete_document(document_id)
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i:i + BATCH]
            dense = embedder.embed_documents([c.text for c in batch])
            sparse = bm25.embed_documents([normalize_ru(c.text) for c in batch])
            store.upsert_chunks(batch, dense, sparse)
        repo.upsert_document(path.name, title, meta.get("url") or "", meta.get("organization") or "",
                             chunks[0].category, len(chunks))
        stats["files"] += 1
        stats["chunks"] += len(chunks)
        log.info("document ingestion: %s -> %d chunks", path.name, len(chunks))
    return stats
