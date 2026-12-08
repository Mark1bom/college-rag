from app.ingestion.types import Page
from app.rag.chunking import chunk_pages, split_text


def test_size_respected_and_overlap_present():
    text = " ".join(f"Предложение номер {i} про практику." for i in range(80))
    chunks = split_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 70 for c in chunks)
    assert chunks[0][-20:].split()[-1] in chunks[1]  # хвост предыдущего есть в следующем


def test_code_block_not_split():
    code = "```\n" + "\n".join(f"line_{i} = {i}" for i in range(60)) + "\n```"
    chunks = split_text("Вступление.\n\n" + code + "\n\nЗаключение.", size=200, overlap=20)
    assert any(c.count("```") == 2 and "line_0" in c and "line_59" in c for c in chunks)


def test_table_not_split():
    table = "\n".join(f"| строка {i} | значение {i} |" for i in range(30))
    chunks = split_text(table, size=200, overlap=20)
    assert len(chunks) == 1 and chunks[0].count("|") == 90


def test_cyrillic_and_metadata():
    pages = [Page(17, "Производственная практика проводится согласно графику. Ёлка и ёж.")]
    chunks = chunk_pages(pages, document_id="d1", document_title="Методичка", source_url="http://x",
                         filename="m.pdf", size=800, overlap=150)
    c = chunks[0]
    assert c.page == 17 and c.chunk_id == "d1-p17-1" and c.source_url == "http://x"
    assert "Ёлка" in c.text and c.payload()["document_title"] == "Методичка"


def test_params_configurable():
    text = "Слово " * 400
    assert len(split_text(text, size=200, overlap=0)) > len(split_text(text, size=1000, overlap=0))
