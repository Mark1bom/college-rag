"""Cover letter generation service."""

import json

from app.llm.base import BaseLLMProvider, LLMError
from app.logging_config import get_logger
from app.services.analyzer import ANTI_HALLUCINATION

logger = get_logger(__name__)

COVER_LETTER_PROMPT = """You are a professional career coach and copywriter.

Write a short, professional cover letter for the candidate applying to the VACANCY below.

Requirements:
- 150-250 words;
- {anti_hallucination}
- No flattery, no clichés like "I dreamed of working at your company since childhood";
- concretely tie the letter to this vacancy (role, stack, problems it mentions);
- highlight 2-4 most relevant skills or projects from the resume (see ANALYSIS);
- end with a confident, neutral call to discuss the role.
- Write in the same language as the resume.

Output ONLY the letter text (plain paragraphs, may start with a greeting line).

=== VACANCY ===
{vacancy}

=== ANALYSIS (JSON) ===
{analysis}

=== RESUME ===
{resume}
"""


def generate_cover_letter(provider: BaseLLMProvider, vacancy_text: str,
                          resume_text: str, analysis: dict) -> str:
    prompt = COVER_LETTER_PROMPT.format(
        anti_hallucination=ANTI_HALLUCINATION,
        vacancy=vacancy_text.strip(),
        analysis=json.dumps(analysis, ensure_ascii=False, indent=2),
        resume=resume_text.strip(),
    )
    logger.info("Cover letter generation started")
    result = provider.chat(prompt)
    word_count = len(result.split())
    if word_count < 40:
        raise LLMError("Сопроводительное письмо получилось слишком коротким. Попробуйте ещё раз.")
    logger.info("Cover letter OK: words=%d", word_count)
    return result
