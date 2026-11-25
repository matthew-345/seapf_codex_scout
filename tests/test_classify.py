"""Tests for scout/classify.py (Pass 1).

Mock provider only. No network. No real API calls.
"""
from __future__ import annotations

import json

import pytest

from scout.classify import (
    _as_bool,
    _as_int_list,
    _as_str_or_none,
    _norm,
    classify_candidate,
)
from scout.config import (
    get_llm_config,
    get_prompts,
    get_rubrics,
    get_schema,
)
from scout.llm import (
    BudgetExceeded,
    CostTracker,
    LLMCallError,
    LLMProvider,
    MockProvider,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

EVIDENCE = "The National Assembly adopted Law 123 on 3 March 2026."


@pytest.fixture(scope="module")
def schema():
    return get_schema()


@pytest.fixture(scope="module")
def rubrics():
    return get_rubrics()


@pytest.fixture(scope="module")
def prompt_template():
    return get_prompts("pass1_v1")


@pytest.fixture(scope="module")
def llm_cfg():
    return get_llm_config()


@pytest.fixture
def long_text():
    """Above min_text_chars (200); contains EVIDENCE verbatim."""
    return (
        "The National Assembly adopted Law 123 on 3 March 2026. "
        "It enters into force immediately and applies to all commercial banks "
        "operating in the country. The law introduces new capital-adequacy "
        "requirements, a deposit-insurance scheme, and a resolution framework "
        "for failing institutions. The Ministry of Economy and Finance will "
        "issue implementing regulations within 90 days. The Governor of the "
        "Central Bank said the reform aligns domestic supervision with "
        "international standards and will take effect from the date of "
        "publication in the official gazette."
    )


def _ok_json(**overrides):
    base = {
        "is_adopted_instrument": True,
        "adoption_evidence": EVIDENCE,
        "criteria_met": [1, 5],
        "exclusion_triggered": None,
        "temporal_ok": True,
        "in_scope_country": True,
        "rationale": "New banking law with significant changes.",
        "confidence": "High",
    }
    base.update(overrides)
    return base


def _run(
    *,
    text,
    country="Cambodia",
    payload=None,
    queue=None,
    provider=None,
    tracker=None,
    candidate_id=1,
    schema,
    rubrics,
    prompt_template,
    llm_cfg,
):
    if provider is None:
        if tracker is None:
            tracker = CostTracker(cap_usd=1.0)
        q = list(queue or [])
        if payload is not None:
            q = [json.dumps(payload)] + q
        provider = MockProvider(cost_tracker=tracker, responses=q)
    result = classify_candidate(
        candidate_id=candidate_id,
        text=text,
        source_country=country,
        source_name="Test Source",
        provider=provider,
        prompt_template=prompt_template,
        schema=schema,
        rubrics=rubrics,
        llm_cfg=llm_cfg,
    )
    return result, provider


# ---------------------------------------------------------------------------
# Skip paths (no LLM call)
# ---------------------------------------------------------------------------

def test_skip_australia(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, provider = _run(
        text=long_text, country="Australia",
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "skip_out_of_scope_country"
    assert provider.calls() == []


def test_skip_new_zealand(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, provider = _run(
        text=long_text, country="New Zealand",
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "skip_out_of_scope_country"
    assert provider.calls() == []


def test_skip_none_text(schema, rubrics, prompt_template, llm_cfg):
    result, provider = _run(
        text=None, schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "skip_text_too_short"
    assert provider.calls() == []


def test_skip_empty_text(schema, rubrics, prompt_template, llm_cfg):
    result, provider = _run(
        text="", schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.reason == "skip_text_too_short"
    assert provider.calls() == []


def test_skip_whitespace_only(schema, rubrics, prompt_template, llm_cfg):
    result, provider = _run(
        text="    \n\t  \n ", schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.reason == "skip_text_too_short"
    assert provider.calls() == []


def test_skip_below_min_text_chars(
    schema, rubrics, prompt_template, llm_cfg
):
    min_chars = llm_cfg["min_text_chars"]
    short = "x " * (min_chars // 2)  # definitely under min_chars
    result, provider = _run(
        text=short, schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.reason == "skip_text_too_short"
    assert provider.calls() == []


# ---------------------------------------------------------------------------
# Pass path
# ---------------------------------------------------------------------------

def test_pass_happy_path(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is True
    assert result.reason == "passed"
    assert result.evidence_verified is True
    assert result.confidence == "High"


def test_pass_with_whitespace_difference_in_evidence(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    # Same sentence, different internal whitespace.
    spaced = "The National Assembly\nadopted  Law 123 on 3 March 2026."
    result, _ = _run(
        text=long_text, payload=_ok_json(adoption_evidence=spaced),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is True
    assert result.evidence_verified is True


# ---------------------------------------------------------------------------
# Adoption failures
# ---------------------------------------------------------------------------

def test_not_adopted(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(is_adopted_instrument=False),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "not_adopted"


def test_no_evidence(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(adoption_evidence=""),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "no_adoption_evidence"


def test_evidence_not_in_text(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text,
        payload=_ok_json(
            adoption_evidence="A sentence that is definitely not in the source."
        ),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    # N2-C: reason string changed.
    assert result.reason == "adoption_evidence_not_verbatim"
    assert result.evidence_verified is False


# ---------------------------------------------------------------------------
# Exclusion / temporal / criteria failures
# ---------------------------------------------------------------------------

def test_exclusion_triggered(long_text, schema, rubrics, prompt_template, llm_cfg):
    exclusion = "draft bills, proposals, or policies not formally adopted"
    result, _ = _run(
        text=long_text, payload=_ok_json(exclusion_triggered=exclusion),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == f"exclusion_triggered:{exclusion}"


def test_temporal_not_ok(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(temporal_ok=False),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "temporal_not_ok"


def test_no_criteria_met(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(criteria_met=[]),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "no_criteria_met"


def test_out_of_scope_from_llm(long_text, schema, rubrics, prompt_template, llm_cfg):
    result, _ = _run(
        text=long_text, payload=_ok_json(in_scope_country=False),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "out_of_scope_country"


# ---------------------------------------------------------------------------
# Malformed model JSON
# ---------------------------------------------------------------------------

def test_malformed_json_not_parseable(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, queue=["this is not json at all"],
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "malformed_json"
    assert result.raw_json is None


def test_malformed_json_missing_keys(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    payload = _ok_json()
    del payload["rationale"]
    del payload["confidence"]
    result, _ = _run(
        text=long_text, payload=payload,
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason.startswith("malformed_json_missing_keys:")
    assert "confidence" in result.reason
    assert "rationale" in result.reason


def test_malformed_json_wrong_types(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    # temporal_ok as a string that isn't "true"/"false"
    result, _ = _run(
        text=long_text, payload=_ok_json(temporal_ok="maybe"),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "malformed_json_type"


def test_malformed_json_criteria_not_list(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, payload=_ok_json(criteria_met="1,2"),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "malformed_json_criteria"


def test_invalid_confidence_is_coerced_to_low(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, payload=_ok_json(confidence="certain"),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    # Pass outcome unchanged; confidence coerced.
    assert result.passed is True
    assert result.confidence == "Low"


# ---------------------------------------------------------------------------
# Criteria parsing tolerances
# ---------------------------------------------------------------------------

def test_criteria_string_digits_accepted(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, payload=_ok_json(criteria_met=["1", "5"]),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is True
    assert result.raw_json["criteria_met"] == ["1", "5"]  # raw preserved


def test_criteria_duplicates_removed(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, payload=_ok_json(criteria_met=[1, 1, 2, 2]),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is True


def test_criteria_out_of_range_dropped(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    # 7 and 8 are out of range; result should be no_criteria_met.
    result, _ = _run(
        text=long_text, payload=_ok_json(criteria_met=[7, 8]),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "no_criteria_met"


# ---------------------------------------------------------------------------
# LLM errors
# ---------------------------------------------------------------------------

class _RaisingProvider(LLMProvider):
    name = "raising"

    def __init__(self, exc):
        super().__init__(model="raising", cost_tracker=CostTracker(cap_usd=1.0))
        self._exc = exc
        self.call_count = 0

    def complete_json(self, system, user):
        self.call_count += 1
        raise self._exc


def test_llm_call_error_is_recorded_not_raised(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    provider = _RaisingProvider(LLMCallError("boom"))
    result, _ = _run(
        text=long_text, provider=provider,
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.passed is False
    assert result.reason == "llm_error"
    assert provider.call_count == 1


def test_budget_exceeded_propagates(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    provider = _RaisingProvider(BudgetExceeded("cap"))
    with pytest.raises(BudgetExceeded):
        _run(
            text=long_text, provider=provider,
            schema=schema, rubrics=rubrics,
            prompt_template=prompt_template, llm_cfg=llm_cfg,
        )


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------

def test_long_text_is_truncated(
    schema, rubrics, prompt_template, llm_cfg
):
    cfg = dict(llm_cfg)
    cfg["max_chars_per_article"] = 300
    big_text = "A " * 500 + EVIDENCE
    result, provider = _run(
        text=big_text, payload=_ok_json(adoption_evidence="A A A"),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=cfg,
    )
    assert result.truncated is True
    # N2-E: whitespace cut means chars_sent may be < 300.
    assert result.text_chars_sent <= 300
    assert result.text_chars_sent > 0


def test_short_text_is_not_truncated(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, _ = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.truncated is False
    assert result.text_chars_sent == len(long_text)


# ---------------------------------------------------------------------------
# Metadata captured on the result
# ---------------------------------------------------------------------------

def test_metadata_model_version_tokens_cost(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    result, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert result.model == provider.model
    assert result.prompt_version == prompt_template["version"]
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    assert result.cost_usd == 0.0  # mock is free


# ---------------------------------------------------------------------------
# Prompt assembly (verify contents reach the model)
# ---------------------------------------------------------------------------

def test_system_prompt_contains_temporal_scope(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    _, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "2026-01-01" in system_sent


def test_system_prompt_contains_all_criteria(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    _, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "1. National direction change" in system_sent
    assert "6. Novelty" in system_sent


def test_system_prompt_contains_all_exclusions(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    _, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "- speeches, election promises, manifestos" in system_sent
    assert "- legally mandated periodic obligations with no discretionary component" in system_sent


def test_system_prompt_contains_adoption_test(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    _, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "competent authority" in system_sent


def test_article_text_reaches_user_prompt(
    long_text, schema, rubrics, prompt_template, llm_cfg
):
    _, provider = _run(
        text=long_text, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    user_sent = provider.calls()[0]["user"]
    assert EVIDENCE in user_sent


def test_article_braces_are_not_expanded(
    schema, rubrics, prompt_template, llm_cfg
):
    # Article contains a literal placeholder name; it must survive intact.
    article = (
        "Text containing the token {temporal_scope} literally. "
        "The National Assembly adopted Law 123 on 3 March 2026. "
        + ("padding sentence. " * 30)
    )
    _, provider = _run(
        text=article, payload=_ok_json(),
        schema=schema, rubrics=rubrics,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    user_sent = provider.calls()[0]["user"]
    assert "{temporal_scope}" in user_sent


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_norm_collapses_whitespace():
    assert _norm("  a \n\t b  ") == "a b"
    assert _norm("") == ""
    assert _norm(None) == ""


def test_as_bool_variants():
    assert _as_bool(True) is True
    assert _as_bool(False) is False
    assert _as_bool("true") is True
    assert _as_bool("false") is False
    assert _as_bool("TRUE") is True
    assert _as_bool("no") is None
    assert _as_bool(1) is None
    assert _as_bool(None) is None


def test_as_int_list_variants():
    assert _as_int_list([1, 2]) == [1, 2]
    assert _as_int_list(["1", "2"]) == [1, 2]
    assert _as_int_list([1, 1, 2]) == [1, 2]
    assert _as_int_list([7, 8]) == []
    assert _as_int_list([]) == []
    assert _as_int_list("1,2") is None
    assert _as_int_list(None) is None
    assert _as_int_list([True, False]) == []  # bools excluded


def test_as_str_or_none_variants():
    assert _as_str_or_none(" hi ") == "hi"
    assert _as_str_or_none("") is None
    assert _as_str_or_none("   ") is None
    assert _as_str_or_none(None) is None
    assert _as_str_or_none(123) is None