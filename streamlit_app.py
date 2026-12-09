"""AI Resume Tailor — Streamlit application entry point."""

import json

import streamlit as st

from app.config import get_settings
from app.logging_config import get_logger, setup_logging
from app.llm.base import LLMError, get_provider
from app.database import repository
from app.services.analyzer import analyze
from app.services.cover_letter import generate_cover_letter
from app.services.resume_adapter import adapt_resume
from app.services.validation import validate_inputs

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger("streamlit_app")
logger.info("Application started; default provider=%s", settings.llm_provider)

st.set_page_config(page_title="AI Resume Tailor", page_icon="🧠", layout="wide")

PROVIDERS = {"Groq": "groq", "OpenRouter": "openrouter",
             "Ollama Cloud": "ollama", "Ollama Local": "ollama-local"}

DEFAULT_MODELS = {
    "groq": [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ],

    "openrouter": [
        "openrouter/free",
        "nvidia/nemotron-3-ultra:free",
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
        "google/gemma-4-26b-a4b:free",
        "recursive/flint-v1.1:free",
    ],

    "ollama": [
        "gpt-oss:120b-cloud",
        "qwen3-coder:480b-cloud",
    ],

    "ollama-local": [
        settings.ollama_local_model,
        "llama3.1",
        "qwen2.5-coder:7b",
        "mistral",
        "phi4",
        "gemma3",
    ],
}


# ---------- helpers ----------

def build_provider(temperature: float):
    """Create provider from sidebar selection; keys come only from .env."""
    name = PROVIDERS[st.session_state.provider]
    model = st.session_state.model.strip() or None
    provider = get_provider(name, settings, temperature)
    if model:
        provider.model = model
    if name == "ollama-local":
        url = st.session_state.get("ollama_url", "").strip()
        if url:
            provider.base_url = url.rstrip("/") + "/"
    return provider


def load_demo(kind: str) -> str:
    try:
        with open(f"data/demo/sample_{kind}.md", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def show_analysis(res: dict) -> None:
    score = res["match_score"]
    color = "green" if score >= 70 else "orange" if score >= 40 else "red"
    st.markdown(f"### Соответствие: :{color}[{score}%]")
    st.progress(min(score, 100) / 100)
    st.markdown(f"**Резюме вакансии:** {res['vacancy_summary']}")

    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Обязательные навыки**")
        for s in res["must_have_skills"]:
            st.markdown(f"- {s}")
        st.markdown("**Желательные навыки**")
        for s in res["nice_to_have_skills"]:
            st.markdown(f"- {s}")
        st.markdown("**Навыки кандидата (совпадают)**")
        for s in res["candidate_matching_skills"]:
            st.markdown(f"- ✅ {s}")
    with cols[1]:
        st.markdown("**Отсутствующие требования**")
        for s in res["missing_skills"]:
            st.markdown(f"- ❌ {s}")
        st.markdown("**Слабые места**")
        for s in res["weak_areas"]:
            st.markdown(f"- ⚠️ {s}")
        st.markdown("**Рекомендации**")
        for s in res["recommendations"]:
            st.markdown(f"- 💡 {s}")


# ---------- session state ----------

# Демо-тексты применяются ДО создания text_area (иначе Streamlit запрещает
# менять st.session_state["vacancy"]/["resume"] после инициализации виджетов).
if "load_demo" not in st.session_state:
    st.session_state.load_demo = None
for _kind, _key in (("vacancy", "vacancy"), ("resume", "resume")):
    if st.session_state.load_demo == _kind:
        st.session_state[_key] = load_demo(_kind)
st.session_state.load_demo = None

st.session_state.setdefault("analysis", None)          # dict | None
st.session_state.setdefault("analysis_id", None)       # int | None
st.session_state.setdefault("adapted_resume", None)    # str | None
st.session_state.setdefault("cover_letter", None)      # str | None
st.session_state.setdefault("view_record", None)       # history view

# ---------- sidebar ----------

with st.sidebar:
    st.header("⚙️ Настройки")

    provider_label = st.selectbox(
        "LLM provider", list(PROVIDERS.keys()),
        index=list(PROVIDERS.values()).index(settings.llm_provider)
        if settings.llm_provider in PROVIDERS.values() else 0,
        key="provider",
    )
    pname = PROVIDERS[provider_label]
    model = st.selectbox(
        "Model", DEFAULT_MODELS[pname],
        index=0, key="model_select",
    )
    custom_model = st.text_input(
        "Или своя модель (приоритетнее)", value="", key="model_input"
    )
    # Ключ "model" не привязан к виджету — его можно безопасно перезаписывать.
    st.session_state.model = custom_model.strip() or model

    temperature = st.slider("Temperature", 0.0, 1.0, float(settings.temperature), 0.05)

    if pname == "ollama-local":
        st.text_input("Ollama URL", value=settings.ollama_local_base_url, key="ollama_url")
        st.caption("Локальный Ollama: API-ключ не нужен. Модель должна быть установлена: "
                   "`ollama pull llama3.1`. Скорость зависит от вашего железа.")

    st.divider()
    if st.button("🗂 Показать историю"):
        st.session_state.goto_history = True
        st.rerun()
    if st.button("🧹 Очистить текущий результат"):
        st.session_state.update({"analysis": None, "analysis_id": None,
                                 "adapted_resume": None, "cover_letter": None})
        st.rerun()

    st.caption("API-ключи читаются только из файла `.env`.")

# ---------- main page ----------

st.title("🧠 AI Resume Tailor")
st.caption("AI-инструмент для анализа вакансии и адаптации резюме под требования работодателя.")

tab_analyze, tab_adapt, tab_history = st.tabs(
    ["🔍 Анализ", "✨ Адаптация", "🗂 История"], key="main_tabs")
if st.session_state.pop("goto_history", False):
    st.session_state.main_tabs = "🗂 История"

# ----- Tab: Analysis -----
with tab_analyze:
    c1, c2 = st.columns(2)
    with c1:
        vacancy_text = st.text_area("ВАКАНСИЯ", height=340,
                                    placeholder="Вставьте текст вакансии сюда...",
                                    key="vacancy")
        if st.button("📋 Загрузить демо-вакансию"):
            st.session_state.load_demo = "vacancy"
            st.rerun()
    with c2:
        resume_text = st.text_area("РЕЗЮМЕ", height=340,
                                   placeholder="Вставьте ваше резюме сюда...",
                                   key="resume")
        if st.button("📋 Загрузить демо-резюме"):
            st.session_state.load_demo = "resume"
            st.rerun()

    if st.button("🔍 Проанализировать", type="primary"):
        errors = validate_inputs(vacancy_text, resume_text, settings.max_input_chars)
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                provider = build_provider(temperature)
                with st.spinner("LLM анализирует вакансию и резюме..."):
                    result = analyze(provider, vacancy_text, resume_text)
                st.session_state.analysis = result
                st.session_state.adapted_resume = None
                st.session_state.cover_letter = None
                try:
                    st.session_state.analysis_id = repository.save_analysis(
                        settings.database_path, vacancy_text, resume_text, result)
                except Exception as db_exc:
                    logger.error("DB save failed: %s", db_exc)
                    st.warning("Результат не сохранён в историю (ошибка SQLite).")
            except LLMError as exc:
                logger.error("Analysis failed: %s", exc)
                st.error(str(exc))
            except Exception as exc:
                logger.exception("Unexpected error during analysis")
                st.error("Непредвиденная ошибка. Подробности — в логе logs/app.log.")

    if st.session_state.analysis:
        st.divider()
        show_analysis(st.session_state.analysis)

# ----- Tab: Adaptation -----
with tab_adapt:
    if not st.session_state.analysis:
        st.info("Сначала выполните анализ на вкладке «Анализ».")
    else:
        a1, a2 = st.columns(2)
        with a1:
            if st.button("✨ Адаптировать резюме", type="primary"):
                try:
                    provider = build_provider(temperature)
                    with st.spinner("LLM адаптирует резюме под вакансию..."):
                        adapted = adapt_resume(provider, vacancy_text, resume_text,
                                               st.session_state.analysis)
                    st.session_state.adapted_resume = adapted
                    if st.session_state.analysis_id:
                        try:
                            repository.update_result(settings.database_path,
                                                     st.session_state.analysis_id,
                                                     adapted_resume=adapted)
                        except Exception as db_exc:
                            logger.error("DB update failed: %s", db_exc)
                except LLMError as exc:
                    logger.error("Adaptation failed: %s", exc)
                    st.error(str(exc))
                except Exception as exc:
                    logger.exception("Unexpected error during adaptation")
                    st.error("Непредвиденная ошибка. Подробности — в логе logs/app.log.")

        with a2:
            if st.button("✉️ Создать сопроводительное"):
                try:
                    provider = build_provider(temperature)
                    with st.spinner("LLM пишет сопроводительное письмо..."):
                        letter = generate_cover_letter(provider, vacancy_text, resume_text,
                                                       st.session_state.analysis)
                    st.session_state.cover_letter = letter
                    if st.session_state.analysis_id:
                        try:
                            repository.update_result(settings.database_path,
                                                     st.session_state.analysis_id,
                                                     cover_letter=letter)
                        except Exception as db_exc:
                            logger.error("DB update failed: %s", db_exc)
                except LLMError as exc:
                    logger.error("Cover letter failed: %s", exc)
                    st.error(str(exc))
                except Exception as exc:
                    logger.exception("Unexpected error during cover letter generation")
                    st.error("Непредвиденная ошибка. Подробности — в логе logs/app.log.")

        st.divider()
        if st.session_state.adapted_resume:
            st.subheader("Адаптированное резюме")
            st.markdown(st.session_state.adapted_resume)
            st.download_button(
                "⬇ Скачать адаптированное резюме",
                data=st.session_state.adapted_resume,
                file_name="adapted_resume.md",
                mime="text/markdown",
            )
        if st.session_state.cover_letter:
            st.subheader("Сопроводительное письмо")
            st.markdown(st.session_state.cover_letter)
            st.download_button(
                "⬇ Скачать сопроводительное письмо",
                data=st.session_state.cover_letter,
                file_name="cover_letter.md",
                mime="text/markdown",
            )
        if not st.session_state.adapted_resume and not st.session_state.cover_letter:
            st.caption("Нажмите кнопки выше, чтобы получить адаптированное резюме и сопроводительное письмо.")

# ----- Tab: History -----
with tab_history:
    try:
        records = repository.list_analyses(settings.database_path)
    except Exception as exc:
        logger.error("History load failed: %s", exc)
        records = []
        st.error("Не удалось прочитать историю (ошибка SQLite).")

    if not records:
        st.info("История пуста. Выполните первый анализ.")
    else:
        for rec in records:
            first_line = (rec.get("vacancy_preview") or "").strip().splitlines()
            title = first_line[0][:70] if first_line else "Без названия"
            with st.container(border=True):
                rc1, rc2, rc3 = st.columns([4, 1, 1])
                rc1.markdown(f"**{title}**\n\n<small>{rec['created_at']}</small>")
                score = rec.get("match_score")
                rc2.markdown(f"Score: **{score if score is not None else '—'}%**")
                if rc3.button("Просмотр", key=f"view_{rec['id']}"):
                    st.session_state.view_record = rec["id"]

        if st.session_state.view_record is not None:
            try:
                full = repository.get_analysis(settings.database_path, st.session_state.view_record)
            except Exception as exc:
                full = None
                logger.error("Record load failed: %s", exc)
            if full:
                st.divider()
                st.subheader(f"Запись №{full['id']} от {full['created_at']}")
                try:
                    show_analysis(json.loads(full["analysis_json"]))
                except (TypeError, ValueError, KeyError):
                    st.warning("Сохранённый анализ повреждён или отсутствует.")
                if full.get("adapted_resume"):
                    st.markdown("#### Адаптированное резюме")
                    st.markdown(full["adapted_resume"])
                if full.get("cover_letter"):
                    st.markdown("#### Сопроводительное письмо")
                    st.markdown(full["cover_letter"])

