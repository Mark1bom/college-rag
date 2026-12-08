from app.rag.types import Candidate

SYSTEM_PROMPT = """Ты — ассистент колледжа, работающий с официальными учебными документами.

Твоя задача — отвечать на вопросы пользователя только на основании
предоставленного контекста.

Правила:

1. Не придумывай факты.
2. Не используй собственные знания, если информации нет в контексте.
3. Если ответа нет в документах, прямо сообщи об этом.
4. Не придумывай даты, номера приказов, правила или требования.
5. Сохраняй смысл исходных документов.
6. После ответа обязательно укажи источники.
7. Если источники противоречат друг другу, сообщи об этом.

Ссылайся на фрагменты номерами в квадратных скобках, например [1]. Отвечай по-русски."""

NO_ANSWER = ("Я не нашёл достаточно информации в предоставленных документах колледжа, "
             "чтобы достоверно ответить на этот вопрос.")


def build_messages(question: str, contexts: list[Candidate]) -> list[dict]:
    blocks = []
    for n, c in enumerate(contexts, start=1):
        page = c.payload.get("page")
        where = f", стр. {page}" if page else ""
        blocks.append(f"[{n}] {c.payload.get('document_title', '')}{where}\n{c.text}")
    user = "Контекст:\n\n" + "\n\n".join(blocks) + f"\n\nВопрос: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def format_citations(sources: list[dict]) -> str:
    lines = []
    for s in sources:
        page = f", стр. {s['page']}" if s.get("page") else ""
        lines.append(f"[{s['n']}] {s['title']}{page}")
    return "Источники:\n\n" + "\n\n".join(lines)
