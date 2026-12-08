"""Robust JSON extraction/parsing from LLM responses."""

import json
import re

ANALYSIS_SCHEMA_KEYS = {
    "match_score": int,
    "vacancy_summary": str,
    "must_have_skills": list,
    "nice_to_have_skills": list,
    "candidate_matching_skills": list,
    "missing_skills": list,
    "weak_areas": list,
    "recommendations": list,
}


def extract_json(text: str) -> dict:
    """Extract the first JSON object from an LLM response.

    Handles ```json fences and surrounding prose. Raises ValueError on failure.
    """
    if not text or not text.strip():
        raise ValueError("Пустой ответ модели")

    candidate = text.strip()

    # 1) fenced block ```json ... ```
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()

    # 2) direct parse
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        # 3) find outermost {...}
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("В ответе модели не найден JSON-объект")
        try:
            obj = json.loads(candidate[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON в ответе модели: {exc}") from exc

    if not isinstance(obj, dict):
        raise ValueError("Ответ модели — не JSON-объект")
    return obj


def validate_analysis(data: dict) -> dict:
    """Validate/normalize the analysis JSON against the expected schema.

    Raises ValueError if structure is unusable. Missing keys are filled with
    safe defaults; match_score clamped to 0..100.
    """
    if not isinstance(data, dict):
        raise ValueError("JSON должен быть объектом")

    result = {}
    for key, typ in ANALYSIS_SCHEMA_KEYS.items():
        value = data.get(key)
        if typ is int:
            try:
                score = int(round(float(value)))
            except (TypeError, ValueError):
                raise ValueError(f"Поле '{key}' отсутствует или не является числом")
            result[key] = max(0, min(100, score))
        elif typ is str:
            result[key] = str(value) if value is not None else ""
        elif typ is list:
            if value is None:
                result[key] = []
            elif isinstance(value, list):
                result[key] = [str(v) for v in value]
            else:
                raise ValueError(f"Поле '{key}' должно быть списком")

    # At least one meaningful field must be present, otherwise treat as bad output
    if not result["vacancy_summary"] and not result["must_have_skills"]:
        raise ValueError("Ответ модели не содержит полезных данных")
    return result
