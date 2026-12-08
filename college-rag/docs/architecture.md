# Архитектура

```
                 ┌──────────────┐
                 │ Streamlit UI │  streamlit_app.py
                 └──────┬───────┘
                        ▼
                 ┌──────────────┐   валидация, сохранение в SQLite
                 │ ChatService  │
                 └──────┬───────┘
                        ▼
                 ┌──────────────┐
                 │ RAGPipeline  │
                 └──────┬───────┘
      ┌─────────────────┴─────────────────┐
      ▼ dense-вектор                      ▼ BM25-вектор (ё→е, стемминг)
  Qdrant: "dense"                     Qdrant: "bm25" (IDF)
      └─────────────────┬─────────────────┘
                        ▼  RRF (RRF_K)
                  top_k кандидатов
                        ▼
                  Reranker (cross-encoder)
                        ▼
              rerank_top_k + порог → нет контекста? → «не нашёл», без LLM
                        ▼
              LLM: primary → fallback  →  ответ + «Источники»
```

1. **Ingestion** (`app/ingestion/pipeline.py`): файлы из `data/documents/`, метаданные из `data/sources.json`, дубликаты по SHA-256, битые файлы пропускаются с записью в лог.
2. **Parsing**: `PDFLoader` (страницы сохраняются), `DOCXLoader` (таблицы как `| a | b |`), `TXTLoader`, `MarkdownLoader`.
3. **Chunking** (`app/rag/chunking.py`): абзацы → предложения → слова; блоки кода и таблицы не режутся; `CHUNK_SIZE`, `CHUNK_OVERLAP` из `.env`.
4. **Embeddings**: `QdrantInferenceProvider` (сервер Qdrant) или `FastEmbedProvider` (локально); интерфейс `embed_documents` / `embed_query`.
5. **Qdrant**: одна коллекция, named vectors `dense` и `bm25`, payload-индексы для фильтров.
6. **Dense retrieval**: косинусная близость, фильтр по `category`.
7. **BM25**: sparse-вектор fastembed `Qdrant/bm25` (russian), IDF на стороне Qdrant.
8. **RRF** (`fusion.py`): `Σ 1/(k+rank)`; в `Candidate.ranks` хранится позиция в каждом списке.
9. **Reranking**: `LocalReranker` (fastembed cross-encoder); при сбое — порядок RRF.
10. **Prompt**: системный prompt из ТЗ + пронумерованные фрагменты `[n] Документ, стр. N`.
11. **LLM**: `GroqProvider`, `OpenRouterProvider`, `OllamaCloudProvider`; `LLMRouter` пробует их по очереди при 429/5xx/таймауте.
12. **Citations**: список «Источники» строится кодом из реально поданных фрагментов, а не генерируется моделью.
13. **SQLite**: `chat_history`, `documents`, `queries` (SQLAlchemy).
14. **Streamlit**: чат (`st.chat_message`/`st.chat_input`), sidebar с параметрами, источники в expander, Debug-панель.
