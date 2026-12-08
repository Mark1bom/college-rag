from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.models import Base, ChatHistory, DocumentRecord, QueryRecord


class Repository:
    def __init__(self, db_path: str = "data/college.db"):
        if db_path == ":memory:":
            self.engine = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                                        connect_args={"check_same_thread": False})
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def add_chat(self, question: str, answer: str, sources: list[dict]) -> int:
        slim = [{k: s.get(k) for k in ("n", "title", "page", "score", "filename")} for s in sources]
        with self._session.begin() as s:
            row = ChatHistory(question=question, answer=answer, sources_json=json.dumps(slim, ensure_ascii=False))
            s.add(row)
            s.flush()
            return row.id

    def recent_chats(self, limit: int = 20) -> list[ChatHistory]:
        with self._session() as s:
            rows = s.scalars(select(ChatHistory).order_by(ChatHistory.id.desc()).limit(limit)).all()
        return list(reversed(rows))

    def add_query(self, query: str, category: str, answered: bool, provider: str, model: str, total_ms: float) -> None:
        with self._session.begin() as s:
            s.add(QueryRecord(query=query, category=category or "", answered=int(answered),
                              provider=provider, model=model, total_ms=total_ms))

    def upsert_document(self, filename, title, url, organization, category, chunks) -> None:
        with self._session.begin() as s:
            row = s.scalar(select(DocumentRecord).where(DocumentRecord.filename == filename))
            if row is None:
                row = DocumentRecord(filename=filename, title=title)
                s.add(row)
            row.title, row.url, row.organization = title, url, organization
            row.category, row.chunks = category, chunks

    def list_documents(self) -> list[DocumentRecord]:
        with self._session() as s:
            return list(s.scalars(select(DocumentRecord).order_by(DocumentRecord.filename)).all())

    def count_queries(self) -> int:
        with self._session() as s:
            return len(s.scalars(select(QueryRecord.id)).all())
