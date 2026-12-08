"""Repository: simple functions over the analyses table."""

import json
import sqlite3
from datetime import datetime

from app.database.db import get_connection
from app.logging_config import get_logger

logger = get_logger(__name__)


def save_analysis(db_path: str, vacancy_text: str, resume_text: str,
                  analysis: dict) -> int:
    """Insert a new analysis row; returns row id."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO analyses (created_at, vacancy_text, resume_text, match_score, analysis_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), vacancy_text, resume_text,
             analysis.get("match_score"), json.dumps(analysis, ensure_ascii=False)),
        )
        conn.commit()
        logger.info("Analysis saved to DB: id=%d score=%s", cur.lastrowid, analysis.get("match_score"))
        return cur.lastrowid
    finally:
        conn.close()


def update_result(db_path: str, analysis_id: int, adapted_resume: str | None = None,
                  cover_letter: str | None = None) -> None:
    """Update adapted resume / cover letter for an existing analysis."""
    conn = get_connection(db_path)
    try:
        if adapted_resume is not None:
            conn.execute("UPDATE analyses SET adapted_resume = ? WHERE id = ?",
                         (adapted_resume, analysis_id))
        if cover_letter is not None:
            conn.execute("UPDATE analyses SET cover_letter = ? WHERE id = ?",
                         (cover_letter, analysis_id))
        conn.commit()
        logger.info("DB record updated: id=%d", analysis_id)
    finally:
        conn.close()


def list_analyses(db_path: str, limit: int = 50) -> list[dict]:
    """Return recent analyses (without full texts) for history view."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, created_at, match_score, substr(vacancy_text, 1, 200) AS vacancy_preview "
            "FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_analysis(db_path: str, analysis_id: int) -> dict | None:
    """Return one full analysis row or None."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
