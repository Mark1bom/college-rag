"""Tests for input validation (no LLM calls)."""

from app.services.validation import validate_inputs, validate_text


def test_empty_vacancy():
    err = validate_text("", "vacancy")
    assert err is not None
    assert "ваканс" in err.lower()


def test_short_vacancy():
    err = validate_text("Нужен python разработчик", "vacancy")
    assert err is not None


def test_normal_vacancy():
    text = "x" * 150
    assert validate_text(text, "vacancy") is None


def test_empty_resume():
    errors = validate_inputs("v" * 200, "")
    assert len(errors) == 1
    assert "резюме" in errors[0].lower()


def test_both_empty():
    errors = validate_inputs("", "")
    assert len(errors) == 2


def test_too_long_input():
    err = validate_text("a" * 50000, "resume", max_chars=30000)
    assert err is not None
    assert "слишком длинный" in err.lower()


def test_whitespace_only_is_empty():
    assert validate_text("   \n\t ", "vacancy") is not None
