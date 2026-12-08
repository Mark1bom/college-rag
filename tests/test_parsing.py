"""Tests for JSON extraction/validation of LLM responses (no real LLM calls)."""

import pytest

from app.services.parsing import extract_json, validate_analysis

GOOD = {
    "match_score": 82,
    "vacancy_summary": "ML Engineer",
    "must_have_skills": ["Python"],
    "nice_to_have_skills": ["Docker"],
    "candidate_matching_skills": ["Python"],
    "missing_skills": ["Kubernetes"],
    "weak_areas": ["PyTorch"],
    "recommendations": ["Add projects"],
}


def test_plain_json():
    import json
    assert extract_json(json.dumps(GOOD))["match_score"] == 82


def test_fenced_json():
    raw = "Here is the result:\n```json\n" + __import__("json").dumps(GOOD) + "\n```\nDone."
    assert extract_json(raw)["vacancy_summary"] == "ML Engineer"


def test_json_with_surrounding_prose():
    raw = "Sure! {" + '"match_score": 50, "vacancy_summary": "s"} extra'
    obj = extract_json(raw)
    assert obj["match_score"] == 50


def test_invalid_json_raises():
    with pytest.raises(ValueError):
        extract_json("this is not json at all")


def test_empty_response_raises():
    with pytest.raises(ValueError):
        extract_json("")


def test_validate_good_analysis():
    result = validate_analysis(dict(GOOD))
    assert result["match_score"] == 82


def test_validate_clamps_score():
    data = dict(GOOD, match_score=150)
    assert validate_analysis(data)["match_score"] == 100
    data = dict(GOOD, match_score=-5)
    assert validate_analysis(data)["match_score"] == 0


def test_validate_missing_score_raises():
    data = dict(GOOD)
    del data["match_score"]
    with pytest.raises(ValueError):
        validate_analysis(data)


def test_validate_list_field_wrong_type_raises():
    data = dict(GOOD, must_have_skills="Python")
    with pytest.raises(ValueError):
        validate_analysis(data)


def test_validate_empty_analysis_raises():
    data = dict(GOOD, vacancy_summary="", must_have_skills=[])
    with pytest.raises(ValueError):
        validate_analysis(data)


def test_validate_fills_missing_lists_with_defaults():
    data = {"match_score": 60, "vacancy_summary": "ok"}
    result = validate_analysis(data)
    assert result["recommendations"] == []
    assert result["missing_skills"] == []
