"""Vacancy/resume analysis service: prompt -> LLM -> validated dict."""

import json

from app.llm.base import BaseLLMProvider, LLMError
from app.logging_config import get_logger
from app.services.parsing import extract_json, validate_analysis

logger = get_logger(__name__)

ANTI_HALLUCINATION = (
    "Use only information explicitly provided in the candidate resume. "
    "Never invent experience, education, employment, projects, technologies, "
    "certifications, achievements, metrics or responsibilities. "
    "If information is missing, do not fabricate it. "
    "Do not invent requirements that are not present in the vacancy text."
)

ANALYSIS_PROMPT = """You are an expert IT recruiter and career analyst.

Analyze the VACANCY against the CANDIDATE RESUME below.

Return ONLY a valid JSON object with exactly this structure (no comments, no extra keys):
{{
  "match_score": <integer 0-100, overall candidate-to-vacancy match>,
  "vacancy_summary": "<2-3 sentence summary of the vacancy>",
  "must_have_skills": ["<required skill/requirement from the vacancy>"],
  "nice_to_have_skills": ["<optional/preferred requirement>"],
  "candidate_matching_skills": ["<skills clearly present in the resume and relevant to the vacancy>"],
  "missing_skills": ["<must-have vacancy skills absent from the resume>"],
  "weak_areas": ["<areas where the candidate has some but insufficient evidence>"],
  "recommendations": ["<concrete, actionable resume improvement advice>"]
}}

Rules:
{anti_hallucination}
Base every conclusion strictly on the texts below. match_score must reflect your genuine assessment.
All list items must be short strings. Write all values in the same language as the resume.

=== VACANCY ===
{vacancy}

=== RESUME ===
{resume}
"""


def analyze(provider: BaseLLMProvider, vacancy_text: str, resume_text: str,
            max_retries: int = 1) -> dict:
    """Run structured analysis. Returns validated dict or raises LLMError."""
    prompt = ANALYSIS_PROMPT.format(
        anti_hallucination=ANTI_HALLUCINATION,
        vacancy=vacancy_text.strip(),
        resume=resume_text.strip(),
    )
    logger.info("Analysis started: vacancy_chars=%d resume_chars=%d",
                len(vacancy_text), len(resume_text))

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = provider.chat(prompt)
            data = extract_json(raw)
            result = validate_analysis(data)
            logger.info("Analysis OK: score=%d attempt=%d", result["match_score"], attempt + 1)
            return result
        except ValueError as exc:
            # bad JSON — retry once with stricter instruction
            last_error = exc
            logger.warning("Bad JSON from model (attempt %d): %s", attempt + 1, exc)
            prompt += "\n\nIMPORTANT: Your previous answer was not valid JSON. Reply with ONLY the JSON object."
        except LLMError:
            raise
    raise LLMError(
        "Модель вернула некорректный JSON дважды. Попробуйте ещё раз или смените модель."
    ) from last_error
