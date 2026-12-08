import re

_WS = re.compile(r"\s+")


def clean_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def normalize_ru(text: str) -> str:
    """Для BM25: нижний регистр, ё -> е, единые пробелы.
    Склонения обрабатывает стеммер (Snowball, russian) внутри fastembed BM25."""
    return clean_whitespace(text.lower().replace("ё", "е"))
