from pathlib import Path

from app.ingestion.types import Page


class DOCXLoader:
    """DOCX не хранит номера страниц, поэтому page=None. Таблицы сохраняются как | a | b |."""

    def load(self, path: Path) -> list[Page]:
        from docx import Document

        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = ["| " + " | ".join(c.text.strip() for c in row.cells) + " |" for row in table.rows]
            parts.append("\n".join(rows))
        text = "\n\n".join(parts).strip()
        return [Page(None, text)] if text else []
