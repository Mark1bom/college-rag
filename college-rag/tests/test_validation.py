import pytest

from app.errors import ValidationError
from app.services.validation import validate_query


def test_empty_and_whitespace():
    for bad in ("", "   ", None):
        with pytest.raises(ValidationError):
            validate_query(bad)


def test_too_long():
    with pytest.raises(ValidationError):
        validate_query("а" * 1001, max_chars=1000)


def test_ok_is_stripped():
    assert validate_query("  Когда практика?  ") == "Когда практика?"
