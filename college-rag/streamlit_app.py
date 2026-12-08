"""College RAG Assistant — Streamlit UI."""
import json

import streamlit as st

from app.config import get_settings
from app.errors import AppError
from app.llm.router import PROVIDER_NAMES
from app.logging_config import setup_logging
from app.rag.categories import CATEGORY_LABELS
from app.services.chat_service import ChatService

st.set_page_config(page_title="College RAG Assistant", page_icon="🎓", layout="wide")


@st.cache_resource
def get_service() -> ChatService:
    s = get_settings()
    setup_logging(s.log_level)
    return ChatService.create(s)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("▼ Источники", expanded=False):
        for src in sources:
            page = f"Страница: {src['page']}" if src.get("page") else "Страница: —"
            st.markdown(f"**📄 [{src['n']}] {src['title']}**  \n{page} · Score: {src['score']}")
            if src.get("url"):
                st.markdown(f"[Открыть источник]({src['url']})")
            st.caption(src["text"][:600] + ("…" if len(src["text"]) > 600 else ""))


def render_debug(result) -> None:
    with st.expander("⚙ Debug information"):
        d, t = result.debug, result.timings
        st.write(f"**Query:** {d.get('query')}")
        st.write(f"**LLM provider:** {result.provider or '—'} · **model:** {result.model or '—'}")
        st.write("**Latency (ms):**", {k: round(v) for k, v in t.items()})
        for key, label in (("dense", "Dense candidates"), ("bm25", "BM25 candidates"),
                           ("fused", "Fused candidates (RRF)"), ("reranked", "Reranked candidates"),
                           ("final_contexts", "Final contexts")):
            if d.get(key):
                st.write(f"**{label}**")
                st.dataframe(d[key], use_container_width=True)
        if d.get("rerank_error"):
            st.warning(f"Rerank не сработал: {d['rerank_error']}")


service = get_service()
settings = service.settings

with st.sidebar:
    st.header("Настройки")
    primary = st.selectbox("LLM provider", PROVIDER_NAMES,
                           index=PROVIDER_NAMES.index(settings.llm_primary) if settings.llm_primary in PROVIDER_NAMES else 0)
    model = st.text_input("Модель (пусто = из .env)", value="")
    top_k = st.slider("top_k (кандидаты)", 5, 50, settings.top_k)
    rerank_top_k = st.slider("rerank_top_k (в LLM)", 1, 10, settings.rerank_top_k)
    threshold = st.slider("Порог релевантности", 0.0, 1.0, float(settings.similarity_threshold), 0.05)
    label = st.selectbox("Фильтр документов", list(CATEGORY_LABELS))
    show_debug = st.checkbox("Показывать Debug", value=False)
    st.caption("Fallback: " + (settings.llm_fallback or "не задан"))

st.title("🎓 College RAG Assistant")
st.caption("Ответы только по официальным документам колледжа, с указанием источников.")

if "messages" not in st.session_state:
    st.session_state.messages = []
    try:
        for row in service.repo.recent_chats(20):
            st.session_state.messages.append({"role": "user", "content": row.question})
            st.session_state.messages.append({"role": "assistant", "content": row.answer,
                                              "sources": [], "history": True})
    except Exception:
        pass

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))

prompt = st.chat_input("Задайте вопрос по документам колледжа")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        opts = service.default_options()
        opts.top_k, opts.rerank_top_k, opts.threshold = top_k, rerank_top_k, threshold
        opts.category = CATEGORY_LABELS[label]
        opts.provider, opts.model = primary, (model.strip() or None)
        try:
            with st.spinner("Ищу в документах…"):
                result = service.ask(prompt, opts)
            st.markdown(result.answer)
            render_sources(result.sources)
            if show_debug:
                render_debug(result)
            st.session_state.messages.append({"role": "assistant", "content": result.answer,
                                              "sources": result.sources})
        except AppError as exc:
            st.error(exc.user_message)
        except Exception:
            st.error("Непредвиденная ошибка. Подробности в logs/app.log.")
            import logging
            logging.getLogger("app").exception("unhandled")
