"""Tests for scout/extract.py (Pass 2).

Mock provider only. No network. No real API calls.
"""
from __future__ import annotations

import json
from datetime import date

import pytest

from scout.config import (
    get_llm_config,
    get_prompts,
    get_rubrics,
    get_schema,
    get_validation,
)
from scout.extract import (
    ExtractResult,
    _lint_assessment,
    _sentence_count,
    _validate_iso_date,
    _word_count,
    extract_candidate,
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

@pytest.fixture(scope="module")
def schema():
    return get_schema()


@pytest.fixture(scope="module")
def rubrics():
    return get_rubrics()


@pytest.fixture(scope="module")
def validation():
    return get_validation()


@pytest.fixture(scope="module")
def prompt_template():
    return get_prompts("pass2_v1")


@pytest.fixture(scope="module")
def llm_cfg():
    return get_llm_config()


@pytest.fixture
def article_text():
    return (
        "The National Assembly adopted Law 123 on 3 March 2026. "
        "It enters into force immediately and applies to all commercial banks. "
        "The Ministry of Economy and Finance will issue implementing rules. "
        "The Governor of the Central Bank said the reform aligns domestic "
        "supervision with international standards. The law was published in "
        "the official gazette on the same day it was adopted."
    )


def _ok_payload(**overrides):
    base = {
        "policy_title": "Banking Law 123",
        "short_title": "KHBank123",
        "country": "Cambodia",
        "region": "Southeast Asia",
        "organization": "National Assembly",
        "editorial_pillar": "Economics",
        "pillar_reason": (
            "Primary objective is banking supervision and market stability."
        ),
        "domain": "Finance & Fiscal Policy",
        "instrument_type": "Legislation",
        "instrument_type_confidence": "High",
        "affected_sectors": ["Finance & Insurance"],
        "adoption_date": "2026-03-03",
        "adoption_date_precision": "day",
        "implementation_date": "2026-03-03",
        "implementation_date_precision": "day",
        "executive_summary": (
            "Cambodia's National Assembly adopted Law 123 on 3 March 2026. "
            "The law applies to commercial banks operating in the country. "
            "The Ministry of Economy and Finance will issue implementing rules."
        ),
        "keywords": "banking, supervision, capital adequacy, Cambodia",
        "original_language_title": "Law 123",
        "official_document_hint": {
            "instrument_title": "Law 123",
            "number": "123",
            "issuing_body": "National Assembly",
        },
        "confidence": "High",
    }
    base.update(overrides)
    return base


def _run(
    *,
    payload=None,
    queue=None,
    provider=None,
    tracker=None,
    text="SOME ARTICLE TEXT LONG ENOUGH TO BE USED BY PASS 2.",
    source_language="en",
    source_state_controlled=0,
    source_tier="1",
    candidate_id=1,
    schema,
    rubrics,
    validation,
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
    result = extract_candidate(
        candidate_id=candidate_id,
        text=text,
        source_language=source_language,
        source_state_controlled=source_state_controlled,
        source_tier=source_tier,
        provider=provider,
        prompt_template=prompt_template,
        schema=schema,
        rubrics=rubrics,
        validation=validation,
        llm_cfg=llm_cfg,
    )
    return result, provider


def _flag_codes(result):
    return {f.code for f in result.flags}


# ---------------------------------------------------------------------------
# Happy path and metadata
# ---------------------------------------------------------------------------

def test_happy_path_clean_extraction(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.ok is True
    assert r.reason == "extracted"
    assert r.confidence == "High"
    assert r.flags == []
    assert r.extracted["policy_title"] == "Banking Law 123"
    assert r.extracted["country"] == "Cambodia"
    assert r.extracted["affected_sectors"] == ["Finance & Insurance"]
    assert r.extracted["official_document_hint"]["number"] == "123"


def test_metadata_captured(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, provider = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.model == provider.model
    assert r.prompt_version == prompt_template["version"]
    assert r.input_tokens > 0
    assert r.output_tokens > 0
    assert r.cost_usd == 0.0  # mock is free


# ---------------------------------------------------------------------------
# Vocabulary enforcement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field,bad_value,vocab_key",
    [
        ("country", "Cambodja", "countries"),
        ("region", "SEAsia", "regions"),
        ("editorial_pillar", "Economy", "pillars"),
        ("domain", "Banking Policy", "domains"),
        ("instrument_type", "Law", "instrument_types"),
    ],
)
def test_invalid_controlled_field_blanked_and_low(
    field, bad_value, vocab_key,
    article_text, schema, rubrics, validation, prompt_template, llm_cfg,
):
    r, _ = _run(
        payload=_ok_payload(**{field: bad_value}),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.ok is True
    assert r.extracted[field] == ""
    assert f"blanked:{field}" in _flag_codes(r)
    assert r.confidence == "Low"


def test_invalid_single_sector_blanked_and_low(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(affected_sectors=["Finance & Insurance", "Not A Sector"]),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["affected_sectors"] == ["Finance & Insurance"]
    assert "blanked:affected_sectors" in _flag_codes(r)
    assert r.confidence == "Low"


def test_sector_list_not_a_list(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(affected_sectors="Finance & Insurance"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["affected_sectors"] == []
    assert "affected_sectors_not_list" in _flag_codes(r)


def test_valid_vocab_preserves_exact_spelling(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    # Deliberately quirky spellings from schema.yaml; must be preserved.
    payload = _ok_payload(
        instrument_type="Defence / Security Pact",
        domain="Defense & Security",
    )
    r, _ = _run(
        payload=payload,
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["instrument_type"] == "Defence / Security Pact"
    assert r.extracted["domain"] == "Defense & Security"


# ---------------------------------------------------------------------------
# Confidence forcing
# ---------------------------------------------------------------------------

def test_confidence_low_when_both_dates_blank(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(
            adoption_date="", adoption_date_precision="",
            implementation_date="", implementation_date_precision="",
        ),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "Low"


def test_confidence_not_forced_low_when_only_implementation_blank(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(
            implementation_date="", implementation_date_precision="",
        ),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "High"


def test_confidence_low_when_organization_blank(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(organization=""),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "Low"


def test_confidence_low_when_state_controlled_and_tier_not_1(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text, source_state_controlled=1, source_tier="3",
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "Low"
    assert "S3" in _flag_codes(r)


def test_confidence_kept_high_when_state_controlled_tier_1(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text, source_state_controlled=1, source_tier="1",
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    # S3 still flagged, but tier-1 state-controlled is not penalised.
    assert r.confidence == "High"
    assert "S3" in _flag_codes(r)


def test_confidence_medium_preserved_when_clean(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(confidence="Medium"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "Medium"


def test_invalid_confidence_coerced_to_low(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(confidence="certain"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.confidence == "Low"


# ---------------------------------------------------------------------------
# Soft flags S2, S4, S5, S6
# ---------------------------------------------------------------------------

def test_s2_assessment_words_flagged(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    summary = (
        "Cambodia's National Assembly adopted a landmark law on 3 March 2026. "
        "The law strengthens supervision of commercial banks. "
        "The Ministry of Economy and Finance will issue implementing rules."
    )
    r, _ = _run(
        payload=_ok_payload(executive_summary=summary),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S2" in _flag_codes(r)
    s2 = next(f for f in r.flags if f.code == "S2")
    assert "landmark" in s2.detail
    assert "strengthens" in s2.detail


def test_s2_case_insensitive(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    summary = (
        "Cambodia's National Assembly adopted a Landmark law. "
        "It covers commercial banks in the country. "
        "Implementation rules are pending."
    )
    r, _ = _run(
        payload=_ok_payload(executive_summary=summary),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S2" in _flag_codes(r)


def test_s4_low_confidence_language(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text, source_language="km",
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S4" in _flag_codes(r)


def test_s4_not_flagged_for_english(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text, source_language="en",
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S4" not in _flag_codes(r)


def test_s5_low_instrument_type_confidence(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(instrument_type_confidence="Low"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S5" in _flag_codes(r)


def test_s6_keywords_too_few(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(keywords="banking, supervision"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S6" in _flag_codes(r)


def test_s6_keywords_too_many(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(keywords="a, b, c, d, e, f"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S6" in _flag_codes(r)


def test_s6_not_flagged_for_three_to_five(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(keywords="banking, supervision, Cambodia"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "S6" not in _flag_codes(r)


# ---------------------------------------------------------------------------
# Summary / title rules
# ---------------------------------------------------------------------------

def test_summary_linebreak_stripped_and_flagged(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    summary = (
        "Cambodia adopted Law 123 on 3 March 2026.\n"
        "It applies to commercial banks.\n"
        "Rules will follow."
    )
    r, _ = _run(
        payload=_ok_payload(executive_summary=summary),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "\n" not in r.extracted["executive_summary"]
    assert "summary_has_linebreak" in _flag_codes(r)


def test_summary_sentence_count_too_few(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(executive_summary="One sentence only."),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H7:summary_sentence_count" in _flag_codes(r)


def test_summary_sentence_count_too_many(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    summary = "One. Two. Three. Four. Five. Six. Seven."
    r, _ = _run(
        payload=_ok_payload(executive_summary=summary),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H7:summary_sentence_count" in _flag_codes(r)


def test_policy_title_too_many_words(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(policy_title=" ".join(["w"] * 16)),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H7:policy_title_words" in _flag_codes(r)


def test_short_title_too_many_words(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(short_title=" ".join(["w"] * 8)),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H7:short_title_words" in _flag_codes(r)


# ---------------------------------------------------------------------------
# Dates and H5
# ---------------------------------------------------------------------------

def test_invalid_date_format_blanked(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(adoption_date="03/03/2026"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["adoption_date"] == ""
    assert "invalid_date:adoption_date" in _flag_codes(r)


def test_invalid_date_precision_blanked(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(adoption_date_precision="year"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["adoption_date_precision"] == ""
    assert "invalid_date_precision:adoption_date_precision" in _flag_codes(r)


def test_date_precision_month_requires_first_of_month(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(
            adoption_date="2026-03-15", adoption_date_precision="month"
        ),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "date_precision_mismatch:adoption_date" in _flag_codes(r)


def test_h5_adoption_after_implementation(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(
            adoption_date="2026-06-01",
            implementation_date="2026-01-01",
        ),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H5:adoption_after_implementation" in _flag_codes(r)
    # Values are kept; Part 8 decides.
    assert r.extracted["adoption_date"] == "2026-06-01"
    assert r.extracted["implementation_date"] == "2026-01-01"


def test_h5_adoption_in_future(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(
            adoption_date="2099-01-01",
            implementation_date="2099-01-01",
        ),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert "H5:adoption_in_future" in _flag_codes(r)
    assert "H5:implementation_in_future" in _flag_codes(r)


# ---------------------------------------------------------------------------
# official_document_hint
# ---------------------------------------------------------------------------

def test_official_document_hint_not_object(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(official_document_hint="Law 123 of 2026"),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.extracted["official_document_hint"] == {
        "instrument_title": "", "number": "", "issuing_body": "",
    }
    assert "official_document_hint_not_object" in _flag_codes(r)


# ---------------------------------------------------------------------------
# Malformed JSON / LLM errors
# ---------------------------------------------------------------------------

def test_malformed_json(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        queue=["not json"],
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.ok is False
    assert r.reason == "malformed_json"
    assert r.raw_json is None


def test_malformed_json_missing_keys(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    payload = _ok_payload()
    del payload["policy_title"]
    del payload["confidence"]
    r, _ = _run(
        payload=payload,
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.ok is False
    assert r.reason.startswith("malformed_json_missing_keys:")
    assert "policy_title" in r.reason
    assert "confidence" in r.reason


class _RaisingProvider(LLMProvider):
    name = "raising"

    def __init__(self, exc):
        super().__init__(model="raising", cost_tracker=CostTracker(cap_usd=1.0))
        self._exc = exc
        self.call_count = 0

    def complete_json(self, system, user):
        self.call_count += 1
        raise self._exc


def test_llm_error_recorded_not_raised(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    provider = _RaisingProvider(LLMCallError("boom"))
    r, _ = _run(
        provider=provider,
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.ok is False
    assert r.reason == "llm_error"
    assert provider.call_count == 1


def test_budget_exceeded_propagates(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    provider = _RaisingProvider(BudgetExceeded("cap"))
    with pytest.raises(BudgetExceeded):
        _run(
            provider=provider,
            text=article_text,
            schema=schema, rubrics=rubrics, validation=validation,
            prompt_template=prompt_template, llm_cfg=llm_cfg,
        )


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------

def test_long_text_truncated(schema, rubrics, validation, prompt_template, llm_cfg):
    cfg = dict(llm_cfg)
    cfg["max_chars_per_article"] = 300
    big_text = "A " * 500
    r, _ = _run(
        payload=_ok_payload(),
        text=big_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=cfg,
    )
    assert r.truncated is True
    assert r.text_chars_sent <= 300
    assert r.text_chars_sent > 0


def test_short_text_not_truncated(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    r, _ = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    assert r.truncated is False
    assert r.text_chars_sent == len(article_text)


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def test_prompt_contains_vocabularies(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    _, provider = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "- Timor-Leste" in system_sent
    assert "- Defence / Security Pact" in system_sent
    assert "- Regulation/Regulatory Change" in system_sent


def test_prompt_contains_h7_numbers(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    _, provider = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "max 15 words" in system_sent
    assert "max 7 words" in system_sent
    assert "3 to 5" in system_sent


def test_prompt_contains_assessment_words_inline(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    _, provider = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    system_sent = provider.calls()[0]["system"]
    assert "landmark" in system_sent
    assert "strengthens" in system_sent


def test_article_text_reaches_user_prompt(
    article_text, schema, rubrics, validation, prompt_template, llm_cfg
):
    _, provider = _run(
        payload=_ok_payload(),
        text=article_text,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    user_sent = provider.calls()[0]["user"]
    assert article_text in user_sent


def test_article_braces_not_expanded(
    schema, rubrics, validation, prompt_template, llm_cfg
):
    article = (
        "Text with {countries} placeholder literally present. "
        + ("padding text. " * 30)
    )
    _, provider = _run(
        payload=_ok_payload(),
        text=article,
        schema=schema, rubrics=rubrics, validation=validation,
        prompt_template=prompt_template, llm_cfg=llm_cfg,
    )
    user_sent = provider.calls()[0]["user"]
    assert "{countries}" in user_sent


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_word_count():
    assert _word_count("a b c") == 3
    assert _word_count("") == 0
    assert _word_count("   ") == 0


def test_sentence_count():
    assert _sentence_count("One.") == 1
    assert _sentence_count("One. Two.") == 2
    assert _sentence_count("One. Two. Three! Four?") == 4
    assert _sentence_count("") == 0


def test_validate_iso_date():
    assert _validate_iso_date("") is True
    assert _validate_iso_date("2026-03-03") is True
    assert _validate_iso_date("2026-13-01") is False
    assert _validate_iso_date("2026/03/03") is False
    assert _validate_iso_date("03-03-2026") is False


def test_lint_assessment():
    words = ["strengthens", "landmark", "historic"]
    assert _lint_assessment("This strengthens the economy.", words) == [
        "strengthens"
    ]
    assert _lint_assessment("A LANDMARK reform.", words) == ["landmark"]
    assert _lint_assessment("No flags here.", words) == []
    assert _lint_assessment("", words) == []