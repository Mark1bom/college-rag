"""Input validation (pure functions, no UI)."""

MIN_TEXT_CHARS = 100


def validate_text(text: str, kind: str, min_chars: int = MIN_TEXT_CHARS,
                  max_chars: int = 30000) -> str | None:
    """Return an error message, or None if input is valid.

    kind: 'vacancy' | 'resume'
    """
    label = {"vacancy": "вакансии", "resume": "резюме"}.get(kind, kind)
    stripped = (text or "").strip()
    if not stripped:
        return f"Введите текст {label}."
    if len(stripped) < min_chars:
        return (f"Введите более подробный текст {label}: "
                f"минимум {min_chars} символов, сейчас {len(stripped)}.")
    if len(stripped) > max_chars:
        return (f"Текст {label} слишком длинный "
                f"(максимум {max_chars} символов). Сократите его.")
    return None


def validate_inputs(vacancy_text: str, resume_text: str,
                    max_chars: int = 30000) -> list[str]:
    """Validate both inputs; return a list of user-friendly errors (empty = OK)."""
    errors = []
    for text, kind in ((vacancy_text, "vacancy"), (resume_text, "resume")):
        err = validate_text(text, kind, max_chars=max_chars)
        if err:
            errors.append(err)
    return errors
