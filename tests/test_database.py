"""Tests for SQLite storage layer (temp DB, no LLM)."""

import json

from app.database.db import get_connection
from app.database.repository import (
    get_analysis,
    list_analyses,
    save_analysis,
    update_result,
)

ANALYSIS = {
    "match_score": 77,
    "vacancy_summary": "Test vacancy",
    "must_have_skills": ["Python"],
    "nice_to_have_skills": [],
    "candidate_matching_skills": ["Python"],
    "missing_skills": [],
    "weak_areas": [],
    "recommendations": ["More detail"],
}


def test_table_created(tmp_path):
    db = str(tmp_path / "test.db")
    conn = get_connection(db)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert "analyses" in names
    finally:
        conn.close()


def test_save_and_get(tmp_path):
    db = str(tmp_path / "test.db")
    rid = save_analysis(db, "vacancy text " * 20, "resume text " * 20, ANALYSIS)
    row = get_analysis(db, rid)
    assert row is not None
    assert row["match_score"] == 77
    assert json.loads(row["analysis_json"])["vacancy_summary"] == "Test vacancy"


def test_update_result(tmp_path):
    db = str(tmp_path / "test.db")
    rid = save_analysis(db, "v", "r", ANALYSIS)
    update_result(db, rid, adapted_resume="# Adapted", cover_letter="Dear hiring team")
    row = get_analysis(db, rid)
    assert row["adapted_resume"] == "# Adapted"
    assert row["cover_letter"] == "Dear hiring team"


def test_list_analyses_order_and_limit(tmp_path):
    db = str(tmp_path / "test.db")
    id1 = save_analysis(db, "first vacancy", "r1", ANALYSIS)
    id2 = save_analysis(db, "second vacancy", "r2", ANALYSIS)
    items = list_analyses(db)
    assert [i["id"] for i in items] == [id2, id1]  # newest first
    assert len(list_analyses(db, limit=1)) == 1


def test_get_missing_returns_none(tmp_path):
    db = str(tmp_path / "test.db")
    assert get_analysis(db, 999) is None
