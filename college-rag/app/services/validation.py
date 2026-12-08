from app.errors import ValidationError


def validate_query(query: str | None, max_chars: int = 1000) -> str:
    q = (query or "").strip()
    if not q:
        raise ValidationError("Введите вопрос.")
    if len(q) > max_chars:
        raise ValidationError(f"Вопрос слишком длинный ({len(q)} символов). Максимум — {max_chars}.")
    return q
