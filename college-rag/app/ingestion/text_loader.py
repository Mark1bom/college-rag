from pathlib import Path

from app.ingestion.types import Page


def _read(path: Path) -> str:
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


class TXTLoader:
    def load(self, path: Path) -> list[Page]:
        text = _read(path).strip()
        return [Page(None, text)] if text else []


class MarkdownLoader(TXTLoader):
    """Markdown читается как текст: chunking сам бережёт ``` и таблицы."""
