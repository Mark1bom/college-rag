https://college-rag-debeytjaa99ajidxzewyx7.streamlit.app/

# AI Resume Tailor

Веб-приложение на **Streamlit**, которое анализирует вакансию и резюме пользователя
с помощью LLM и адаптирует резюме под конкретную вакансию: оценка соответствия,
поиск gap'ов, переработка резюме и генерация сопроводительного письма.

> AI-инструмент для анализа вакансии и адаптации резюме под требования работодателя.

## Возможности

- 📝 вставка текста вакансии и резюме (или загрузка демо-данных);
- 🔍 анализ вакансии через LLM: краткое резюме, must-have / nice-to-have навыки;
- ✅ сопоставление навыков кандидата с требованиями, поиск отсутствующих и слабых мест;
- 📊 числовая оценка соответствия (match score 0–100, возвращает LLM, не random);
- 💡 рекомендации по улучшению резюме;
- ✨ адаптация резюме под вакансию в Markdown (без выдуманных фактов);
- ✉️ генерация сопроводительного письма (150–250 слов);
- 🗂 история анализов в SQLite с просмотром сохранённых результатов;
- ⬇ скачивание результатов в `.md`;
- 🔌 переключаемые LLM-провайдеры: Groq, OpenRouter, Ollama Cloud, **Ollama Local** (без интернета и API-ключа).

## Архитектура

```text
Streamlit UI (streamlit_app.py)
     ↓
Input validation (app/services/validation.py)
     ↓
Analyzer — prompt + JSON schema (app/services/analyzer.py)
     ↓
LLM Provider abstraction (app/llm/: base → groq / openrouter / ollama / ollama-local)
     ↓
Structured result (app/services/parsing.py — extract & validate JSON)
     ↓
Resume adapter (app/services/resume_adapter.py)
     ↓
Cover letter generator (app/services/cover_letter.py)
     ↓
SQLite history (app/database/: db.py + repository.py)
```

Простая модульная структура без RAG, векторных БД, LangChain, ORM, Docker и микросервисов.

## Структура проекта

```text
ai-resume-tailor/
├── streamlit_app.py          # UI (единственная точка входа)
├── app/
│   ├── config.py             # настройки из .env
│   ├── logging_config.py     # стандартный logging → logs/app.log
│   ├── llm/                  # провайдеры LLM (абстракция + 3 реализации)
│   ├── services/             # analyzer, resume_adapter, cover_letter, validation, parsing
│   └── database/             # sqlite connection + repository
├── data/demo/                # вымышленные демо-данные (vacancy + resume)
├── tests/                    # pytest: validation, parsing, database (без реальных LLM)
├── logs/                     # app.log
├── .env.example
├── requirements.txt
└── README.md
```

## Установка

```bash
git clone <ваш-репозиторий>
cd ai-resume-tailor
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Затем:

```bash
pip install -r requirements.txt
```

Создайте файл `.env` по примеру `.env.example` и впишите свои ключи:

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

Запуск:

```bash
streamlit run streamlit_app.py
```

Тесты:

```bash
pytest
```

## Конфигурация (.env)

| Переменная | Назначение |
|---|---|
| `LLM_PROVIDER` | Провайдер по умолчанию: `groq` или `openrouter` |
| `GROQ_API_KEY` / `GROQ_MODEL` | Ключ и модель Groq (бесплатный console.groq.com) |
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | Ключ и модель OpenRouter |
| `OLLAMA_API_KEY` / `OLLAMA_MODEL` | Ключ и модель Ollama Cloud |
| `OLLAMA_LOCAL_BASE_URL` | URL локального Ollama (default `http://localhost:11434/v1`) |
| `OLLAMA_LOCAL_MODEL` | Модель локального Ollama по умолчанию (например `llama3.1`) |
| `TEMPERATURE` | Температура по умолчанию (0.0–1.0, default 0.2) |
| `MAX_INPUT_CHARS` | Лимит длины входных текстов (default 30000) |
| `DATABASE_PATH` | Путь к SQLite (default `data/resume_tailor.db`) |
| `LOG_LEVEL` | Уровень логирования (INFO/DEBUG) |

API-ключи читаются **только** из `.env`. В коде ключей нет. Файл `.env` добавлен в `.gitignore`.

### Провайдеры

- **Groq** (основной): быстрый, есть generous free tier — https://console.groq.com
- **OpenRouter** (fallback): агрегатор моделей, часть моделей бесплатна с лимитами — https://openrouter.ai
- **Ollama Cloud**: OpenAI-совместимый облачный API (`https://ollama.com/v1`).
  ⚠️ Для облачных моделей требуется аккаунт с кредитами (плата за токены).
- **Ollama Local** (полностью бесплатно, без интернета): сервер `http://localhost:11434/v1`.
  Установка и запуск локальных моделей:
  ```bash
  # 1. Установить Ollama: https://ollama.com/download
  # 2. Скачать модель (однократно):
  ollama pull llama3.1          # или qwen2.5-coder:7b, mistral, phi4, gemma3
  # 3. Сервер запускается автоматически (или командой `ollama serve`)
  ```
  В приложении выберите провайдер **Ollama Local**, укажите имя скачанной модели —
  API-ключ не нужен. Качество и скорость зависят от модели и вашего железа
  (для llama3.1 8B рекомендуется ~8 ГБ RAM/VRAM).
  Бесплатность любого облачного провайдера зависит от текущего free tier и rate limits — это ограничение на стороне провайдера, а не приложения.

## Защита от галлюцинаций

Во все prompts встроено правило:

```text
Use only information explicitly provided in the candidate resume.
Never invent experience, education, employment, projects, technologies,
certifications, achievements, metrics or responsibilities.
If information is missing, do not fabricate it.
```

Адаптированное резюме может только переформулировать, перегруппировать и подсветить
факты из исходного резюме — новые компании, должности, технологии и метрики добавляться не должны.
Тем не менее проверяйте результат перед отправкой работодателю.

## Обработка ошибок и логирование

- Валидация входа до обращения к LLM (пустой/короткий/слишком длинный текст);
- Корректный парсинг JSON из ответа модели: извлечение из ```блоков, один retry при битом JSON;
- Понятные сообщения пользователю при отсутствии/ошибке API-ключа, timeout, rate limit, сетевых ошибках;
- Приложение не падает ни при одном из этих сценариев;
- Все события пишутся в `logs/app.log` (размеры входов, время ответа, ошибки).
  Логи **не содержат** API-ключей и полных текстов резюме (только метаданные).

## Ограничения (честно)

- Качество анализа полностью зависит от выбранной LLM и модели;
- Free-tier API имеют суточные/минутные лимиты (rate limits), которые провайдер может менять;
- LLM может ошибаться: score и выводы — ориентир, а не истина;
- Приложение **не гарантирует** прохождение ATS-фильтров;
- Адаптированное резюме не должно содержать выдуманных данных — финальную проверку делает человек.

---

## Использованные технологии

```text
Python
Streamlit
SQLite
LLM API
Groq / OpenRouter / Ollama Cloud / Ollama Local
Python logging
python-dotenv
pytest
```

## Соответствие требованиям практики

| Требование | Реализация |
|---|---|
| Модульная структура | `app/` (llm / services / database) |
| UI | Streamlit (3 вкладки: Анализ, Адаптация, История) |
| Хранение данных | SQLite (`data/resume_tailor.db`, таблица `analyses`) |
| Обработка ошибок | try/except + валидация входа + парсинг JSON с retry |
| Логирование | стандартный `logging` → `logs/app.log` |
| Конфигурация | `.env` + `python-dotenv`, ключи не в коде |
| README | README.md (установка, архитектура, ограничения) |
| Тестирование | pytest: validation, parsing, database (без реальных LLM-запросов) |
| AI | реальные вызовы LLM API (Groq / OpenRouter / Ollama Cloud / Ollama Local) |
| Скачивание результатов | `st.download_button` (.md) |
