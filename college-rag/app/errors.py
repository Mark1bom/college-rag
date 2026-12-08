"""Ошибки приложения с понятным пользователю сообщением."""


class AppError(Exception):
    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


class ValidationError(AppError):
    """Некорректный ввод пользователя (fallback LLM не нужен)."""
