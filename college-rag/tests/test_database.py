import json

from app.database.repository import Repository


def test_chat_history_roundtrip(tmp_path):
    repo = Repository(str(tmp_path / "t.db"))
    repo.add_chat("в1", "о1", [{"n": 1, "title": "Док", "page": 3, "score": 0.9, "filename": "d.pdf", "text": "x"}])
    repo.add_chat("в2", "о2", [])
    rows = repo.recent_chats()
    assert [r.question for r in rows] == ["в1", "в2"]
    assert json.loads(rows[0].sources_json)[0]["page"] == 3
    assert "text" not in json.loads(rows[0].sources_json)[0]


def test_documents_upsert_and_queries():
    repo = Repository(":memory:")
    repo.upsert_document("a.pdf", "A", "", "Орг", "practice", 5)
    repo.upsert_document("a.pdf", "A2", "", "Орг", "practice", 7)
    docs = repo.list_documents()
    assert len(docs) == 1 and docs[0].title == "A2" and docs[0].chunks == 7
    repo.add_query("q", "practice", True, "groq", "m", 12.5)
    assert repo.count_queries() == 1
