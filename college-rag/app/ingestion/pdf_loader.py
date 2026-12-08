from __future__ import annotations

import logging
from pathlib import Path

from app.ingestion.types import Page

log = logging.getLogger("app.ingestion")


class PDFLoader:
    def load(self, path: Path) -> list[Page]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:  # битая страница не должна ронять весь документ
                log.warning("PDF %s стр. %d не читается: %s", path.name, number, exc)
                continue
            if text:
                pages.append(Page(number, text))
        return pages
