"""Resume adaptation service: rewrite resume to fit the vacancy (no fabrication)."""

import json

from app.llm.base import BaseLLMProvider, LLMError
from app.logging_config import get_logger
from app.services.analyzer import ANTI_HALLUCINATION

logger = get_logger(__name__)

ADAPT_PROMPT = """You are a professional resume writer for the IT industry.

Rewrite the candidate's RESUME so it better matches the VACANCY, using the ANALYSIS results.

Strict rules:
{anti_hallucination}
- Only rephrase, reorder, emphasize and restructure facts already present in the resume.
- Do NOT change real data (names, dates, companies, positions, employers, education).
- Use the vacancy's terminology when it accurately describes the candidate's real experience.
- Highlight the most relevant experience and skills first.
- Remove or shorten content irrelevant to the vacancy if it helps focus.

Output format: Markdown resume:
# Name Surname
## Summary
## Skills
## Experience
### Company — Position
...
## Projects
## Education

If the original resume uses a different structure, preserve its structure as much as possible.
Output ONLY the Markdown resume, no commentary.

=== VACANCY ===
{vacancy}

=== ANALYSIS (JSON) ===
{analysis}

=== ORIGINAL RESUME ===
{resume}
"""


def adapt_resume(provider: BaseLLMProvider, vacancy_text: str, resume_text: str,
                 analysis: dict) -> str:
    """Return adapted resume as Markdown text. Raises LLMError on failure."""
    prompt = ADAPT_PROMPT.format(
        anti_hallucination=ANTI_HALLUCINATION,
        vacancy=vacancy_text.strip(),
        analysis=json.dumps(analysis, ensure_ascii=False, indent=2),
        resume=resume_text.strip(),
    )
    logger.info("Resume adaptation started: resume_chars=%d", len(resume_text))
    result = provider.chat(prompt)
    if len(result) < 50:
        raise LLMError("Модель вернула слишком короткий ответ при адаптации резюме. Попробуйте ещё раз.")
    logger.info("Resume adaptation OK: output_chars=%d", len(result))
    return result
