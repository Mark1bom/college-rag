"""SQLite connection & schema (stdlib only)."""

import os
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    vacancy_text TEXT NOT NULL,
    resume_text TEXT NOT NULL,
    match_score INTEGER,
    analysis_json TEXT,
    adapted_resume TEXT,
    cover_letter TEXT
);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open SQLite DB and ensure schema exists."""
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    conn.commit()
    return conn
