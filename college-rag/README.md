# College RAG Assistant

Локальный ассистент по учебным документам Российского университета кооперации (колледж, учебная практика УП.01).
Ответы строятся **только** по загруженным документам, с указанием источника и страницы.

> **Статус проверки.** Код написан и покрыт тестами, но в среде разработки не было сети: `pip install`,
> подключение к Qdrant Cloud, загрузка моделей и реальные запросы к LLM **не запускались**. Тесты на заглушках
> (chunking, RRF, retrieval-пайплайн, валидация) выполнены; тесты БД и LLM-роутера требуют `httpx`/`sqlalchemy`
> и запускаются через `pytest` после установки зависимостей. Первый запуск `ingest.py` и `streamlit run` — на вашей машине.

## Возможности
- Hybrid retrieval: dense + BM25 (Qdrant) → RRF → reranker → LLM.
- Русский язык: ё/е, стемминг BM25 (Snowball, russian), multilingual-эмбеддинги и reranker, UI на русском.
- Цитаты с номером страницы (PDF), фильтр по категориям (Практика, Методички, Положения, Учебные планы).
- Fallback между LLM (Groq / OpenRouter / Ollama Cloud), без одновременных вызовов.
- Если контекст не найден или ниже порога — LLM **не вызывается**.
- SQLite-история, `logs/app.log`, замеры задержек, debug-панель.

## Архитектура
```
Streamlit UI → ChatService → RAGPipeline
   запрос → [dense-вектор] + [BM25-вектор] → Qdrant (2 поиска) → RRF → top_k
   → reranker → top rerank_top_k → порог → LLM (primary → fallback) → ответ + источники
```
Подробнее: `docs/architecture.md`.

## RAG pipeline
1. Валидация запроса (пустой / длиннее `MAX_QUERY_CHARS`).
2. Dense-эмбеддинг запроса и BM25-кодирование (текст нормализуется: нижний регистр, ё→е).
3. Два независимых поиска в Qdrant с общим фильтром по `category`.
4. RRF-слияние: `score = Σ 1/(RRF_K + rank)`.
5. Reranker переупорядочивает `TOP_K` кандидатов, в LLM идут `RERANK_TOP_K`.
6. Порог `SIMILARITY_THRESHOLD`: оценка — rerank-score (нормализованный в 0–1), а без reranker — лучший косинус dense.
   Значение 0.35 стартовое; **откалибруйте его на своих документах** через `scripts/evaluate.py` и debug-панель.

## Hybrid retrieval
Dense и BM25 запрашиваются отдельно (а не одним серверным hybrid-запросом), чтобы
(а) `RRF_K` задавался из `.env`, (б) debug-панель показывала кандидатов каждого метода.

## BM25
Sparse-векторы считает `fastembed` (`Qdrant/bm25`, язык `russian`), IDF вычисляет Qdrant
(`Modifier.IDF` в схеме коллекции). Серверный BM25 Qdrant Cloud Inference требует параметра средней длины
документа; локальное кодирование этого избегает. Elasticsearch/Redis не используются.

## Reranking
`LocalReranker` — cross-encoder через fastembed (`RERANKER_MODEL`, по умолчанию
`jinaai/jina-reranker-v2-base-multilingual`, большая модель — первая загрузка долгая). `RERANKER=none` отключает.
`OpenRouterReranker` **не реализован**: подтверждённого бесплатного rerank-API я не нашёл. При сбое
модели пайплайн продолжает с порядком RRF и пишет предупреждение в debug.

## LLM providers
Выбор через `.env`: `LLM_PRIMARY`, `LLM_FALLBACK`. Модель не хардкодится: `GROQ_MODEL`, `OPENROUTER_MODEL`, `OLLAMA_MODEL`.
Fallback срабатывает на таймаут, сетевой сбой, 429, 5xx, неверный/отсутствующий ключ. Ошибка запроса (400) — не срабатывает.
При `FREE_MODE=true` OpenRouter принимает только `openrouter/free` или модели с суффиксом `:free`.

Что проверено по официальным страницам (декабрь 2026):
- **Ollama Cloud**: free-план — лёгкое использование, 1 одновременная модель; небольшой месячный лимит на «стартовые» модели,
  остальные — за кредиты (pay-as-you-go). Бесплатность конкретной модели проверяйте на ollama.com/pricing.
- **Groq, OpenRouter**: актуальные лимиты free-tier я не проверял. Смотрите их страницы тарифов; приложение корректно обрабатывает 429.

## Embeddings
- `EMBEDDING_PROVIDER=qdrant_inference` (по умолчанию): `intfloat/multilingual-e5-small`, 384 измерения.
  По документации Qdrant эта модель бесплатна, в том числе на free-tier кластерах. Inference должен быть включён на кластере.
  Для E5 добавляются префиксы `query:` / `passage:` — я не проверял, добавляет ли их Qdrant сам.
- `EMBEDDING_PROVIDER=fastembed`: локально, без ключа (`paraphrase-multilingual-MiniLM-L12-v2`, 384).
- Коллекция привязана к модели: при смене провайдера выполните `python scripts/rebuild_index.py`.

## Qdrant
Qdrant Cloud Free: по данным pricing-страницы — один узел, 1 ГБ RAM и 4 ГБ диска. Коллекция: dense-вектор `dense`
(cosine) + sparse `bm25` (IDF). Payload: `document_id, document_title, filename, source_url, page, chunk_id, text,
document_date, organization, category`. Keyword-индексы: `document_id, category, filename`.

## Установка
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # заполните ключи
```
Зависимости: `httpx` вместо SDK `groq`/`openai` — один способ вызова всех трёх провайдеров и единая обработка ошибок.
Отдельных библиотек для reranking не нужно: он есть в `fastembed`.

## API keys
| Ключ | Обязательность |
|---|---|
| `QDRANT_URL`, `QDRANT_API_KEY` | обязательны |
| `GROQ_API_KEY` **или** `OPENROUTER_API_KEY` **или** `OLLAMA_API_KEY` | нужен минимум один (для выбранного primary) |
| остальные LLM-ключи | optional (fallback) |

## Документы
В `data/documents/` лежит только `up01_task.txt` — текст задания на УП.01, который вы предоставили
(`source_type: user_provided`, не официальный документ).
Официальные документы колледжа публикуются на https://www.ruc.su/sveden/document/ (ссылки на Google Drive).
Скачайте нужные PDF (например, положения о текущем контроле и промежуточной аттестации, порядок зачёта практики,
рабочую программу УП по вашей специальности) в `data/documents/` и добавьте запись в `data/sources.json`
с реальным URL, датой документа и `category` (`practice | methodical | regulations | curriculum`). Ничего не выдумывайте:
если даты нет в документе — оставьте `null`. Проверьте лицензию на распространение перед публикацией PDF на GitHub.

## Индексация документов
```bash
python scripts/ingest.py            # добавить / обновить
python scripts/rebuild_index.py     # пересоздать коллекцию
```

## Запуск
```bash
streamlit run streamlit_app.py
```

## Тестирование
```bash
pytest                       # без сети и ключей
python scripts/evaluate.py   # Recall@K и MRR по data/evaluation/questions.json
```
Вопросы в `questions.json` относятся к `up01_task.txt`; после добавления настоящих документов дополните набор.

## Vercel deployment
Streamlit — долгоживущий сервер с WebSocket-сессиями, а не serverless-функция. Vercel объявил нативные WebSocket в public beta
(22.06.2026), но соединение закрывается по лимиту длительности функции, и официальной поддержки Streamlit на Vercel я не нашёл
(на форуме Streamlit — «Vercel не поддерживает»). Поэтому **готового `vercel.json` для Streamlit здесь нет**, и я не утверждаю, что это работает.
Рабочие варианты: Streamlit Community Cloud, Hugging Face Spaces (Streamlit) или Render/Fly.io (условия бесплатных планов проверьте сами).
Если Vercel обязателен: вынести `RAGPipeline` в отдельный FastAPI-слой (`/api/ask`) на Vercel, а интерфейс Streamlit держать на одном
из хостингов выше. Такой API-слой в проект не добавлен.

SQLite на serverless/эфемерной файловой системе не сохраняется между перезапусками; в этом случае источник истины — Qdrant.

## Сценарий демонстрации
1. `streamlit run streamlit_app.py`.
2. Вопрос: «Сколько файлов с кодом должно быть в программе?» (по заданию УП.01). С официальными PDF — «Когда начинается производственная практика?».
3. Показать ответ и раскрыть блок «Источники» (документ, страница, score).
4. Для PDF показать страницу в исходном файле.
5. Вопрос вне документов: «Какой будет курс доллара в 2030 году?» → «Я не нашёл достаточно информации…», LLM не вызывалась.
6. Включить «Показывать Debug»: dense / BM25 / fused (поле `ranks` — позиции в каждом списке) / reranked.
7. Показать SQLite: `sqlite3 data/college.db "select question, created_at from chat_history;"`.
8. Показать `logs/app.log` (retrieval, latency, fallback; ключей в логе нет).

## Ограничения
- Не запускалось end-to-end (см. «Статус проверки»): возможны правки при первом запуске, особенно вызовы `fastembed` / `qdrant-client` разных версий.
- DOCX/TXT/MD без номеров страниц; сканы PDF без текстового слоя пропускаются (OCR нет).
- Порог релевантности нужно калибровать; reranker-модель большая.
- Лимиты бесплатных LLM меняются и могут быть исчерпаны.
- Официальных документов колледжа в репозитории пока нет (см. «Документы»).

## Возможные улучшения
OCR для сканов; OpenRouter-reranker после проверки API; API-слой FastAPI; кэш эмбеддингов запросов; LLM-as-a-judge.
