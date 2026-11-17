"""Tests for scout/llm.py.

No network. No real API calls. The mock provider is the only provider that
ever runs here. The DeepSeek provider is only constructed in tests that
assert it refuses to construct.
"""
from __future__ import annotations

import pytest

from scout.llm import (
    BudgetExceeded,
    CostTracker,
    DeepSeekProvider,
    LLMConfigError,
    LLMNotConfigured,
    MockProvider,
    estimate_cost,
    get_provider,
    load_llm_config,
    parse_json_loose,
)


# ---------------------------------------------------------------------------
# config / pricing
# ---------------------------------------------------------------------------

def test_load_llm_config_default_model():
    cfg = load_llm_config()
    assert cfg["default_model"] == "deepseek-flash"
    assert "deepseek-flash" in cfg["models"]
    flash = cfg["models"]["deepseek-flash"]
    assert flash["input_usd_per_1m_tokens"] == 0.30
    assert flash["output_usd_per_1m_tokens"] == 1.20
    assert cfg["max_chars_per_article"] >= 100
    assert cfg["min_text_chars"] >= 0
    assert len(cfg["assessment_words"]) >= 15


def test_estimate_cost_uses_config():
    # deepseek-flash: 0.30 in / 1.20 out per 1M tokens.
    # 1000 in + 500 out = (1000*0.30 + 500*1.20)/1e6 = (300 + 600)/1e6
    assert estimate_cost("deepseek-flash", 1000, 500) == pytest.approx(0.0009)


def test_estimate_cost_zero_tokens():
    assert estimate_cost("deepseek-flash", 0, 0) == 0.0


def test_estimate_cost_unknown_model_raises():
    with pytest.raises(LLMConfigError, match="not in config/llm.yaml"):
        estimate_cost("no-such-model", 100, 100)


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def test_parse_json_loose_plain():
    assert parse_json_loose('{"y": 2}') == {"y": 2}


def test_parse_json_loose_strips_fence():
    raw = '```json\n{"x": 1}\n```'
    assert parse_json_loose(raw) == {"x": 1}


def test_parse_json_loose_strips_plain_fence():
    raw = '```\n{"x": 3}\n```'
    assert parse_json_loose(raw) == {"x": 3}


def test_parse_json_loose_rejects_non_dict():
    assert parse_json_loose("[1, 2, 3]") is None
    assert parse_json_loose('"hello"') is None
    assert parse_json_loose("42") is None
    assert parse_json_loose("null") is None


def test_parse_json_loose_returns_none_on_bad_input():
    assert parse_json_loose("") is None
    assert parse_json_loose("   ") is None
    assert parse_json_loose("not json") is None
    assert parse_json_loose("{broken: true}") is None


def test_parse_json_loose_returns_none_on_non_string():
    assert parse_json_loose(None) is None  # type: ignore[arg-type]
    assert parse_json_loose(123) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------

def test_cost_tracker_records_and_accumulates():
    t = CostTracker(cap_usd=10.0)
    t.record(0.5)
    t.record(0.25)
    assert t.spent_usd == pytest.approx(0.75)
    assert t.calls == 2


def test_cost_tracker_raises_over_cap():
    t = CostTracker(cap_usd=1.0)
    t.record(0.9)
    with pytest.raises(BudgetExceeded):
        t.check(0.2)


def test_cost_tracker_allows_exact_cap():
    t = CostTracker(cap_usd=1.0)
    t.record(0.7)
    t.check(0.3)  # exactly at cap — no raise
    assert t.spent_usd == pytest.approx(0.7)


def test_cost_tracker_allows_under_cap():
    t = CostTracker(cap_usd=10.0)
    t.check(5.0)  # nothing spent yet, well under


def test_cost_tracker_zero_cap_blocks_first_call():
    t = CostTracker(cap_usd=0.0)
    with pytest.raises(BudgetExceeded):
        t.check(0.001)


# ---------------------------------------------------------------------------
# MockProvider
# ---------------------------------------------------------------------------

def test_mock_is_deterministic():
    p1 = MockProvider(responses=['{"result": "A"}'])
    p2 = MockProvider(responses=['{"result": "A"}'])
    r1 = p1.complete_json("sys", "usr")
    r2 = p2.complete_json("sys", "usr")
    assert r1.parsed == r2.parsed == {"result": "A"}
    assert r1.raw_text == r2.raw_text


def test_mock_consumes_queue_fifo():
    p = MockProvider(responses=['{"i": 1}', '{"i": 2}'])
    assert p.complete_json("s", "u").parsed == {"i": 1}
    assert p.complete_json("s", "u").parsed == {"i": 2}
    # Third call falls back to the default response.
    assert p.complete_json("s", "u").parsed == {"_mock": True}


def test_mock_default_response_when_queue_empty():
    p = MockProvider(default_response='{"fallback": true}')
    assert p.complete_json("s", "u").parsed == {"fallback": True}


def test_mock_bad_json_returns_none():
    p = MockProvider(responses=["not json at all"])
    r = p.complete_json("s", "u")
    assert r.parsed is None
    assert r.raw_text == "not json at all"


def test_mock_zero_cost():
    p = MockProvider(responses=['{"a":1}'])
    r = p.complete_json("s", "u")
    assert r.estimated_cost == 0.0
    assert p.cost_tracker.spent_usd == 0.0
    assert p.cost_tracker.calls == 1


def test_mock_ignores_small_cap():
    tracker = CostTracker(cap_usd=0.0)
    p = MockProvider(cost_tracker=tracker, responses=['{"a":1}'])
    r = p.complete_json("s", "u")
    assert r.estimated_cost == 0.0
    assert tracker.spent_usd == 0.0
    assert tracker.calls == 1


def test_mock_records_calls():
    p = MockProvider(responses=['{"a":1}'])
    p.complete_json("sys", "usr")
    calls = p.calls()
    assert len(calls) == 1
    assert calls[0]["system"] == "sys"
    assert calls[0]["user"] == "usr"
    assert calls[0]["model"] == "mock"


def test_mock_reset_clears_state():
    p = MockProvider(responses=['{"a":1}'])
    p.complete_json("s", "u")
    p.reset()
    assert p.calls() == []


def test_mock_keyed_response():
    p = MockProvider(default_response="fallback")
    key = MockProvider._make_key("sys", "usr")
    p.set_response(key, '{"keyed": true}')
    # Queue is empty, so keyed lookup wins over default.
    assert p.complete_json("sys", "usr").parsed == {"keyed": True}
    # Different key -> default.
    assert p.complete_json("other", "args").raw_text == "fallback"


def test_mock_set_default_override():
    p = MockProvider()
    p.set_default('{"overridden": true}')
    assert p.complete_json("s", "u").parsed == {"overridden": True}


# ---------------------------------------------------------------------------
# DeepSeekProvider — refusal paths only, never a real call
# ---------------------------------------------------------------------------

def test_deepseek_requires_api_key(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_LLM", "1")
    tracker = CostTracker(cap_usd=1.0)
    with pytest.raises(LLMNotConfigured, match="API_KEY"):
        DeepSeekProvider(
            model="deepseek-flash",
            cost_tracker=tracker,
            api_key="",
            base_url="https://api.deepseek.com",
        )


def test_deepseek_requires_allow_real_llm(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-not-used")
    monkeypatch.delenv("ALLOW_REAL_LLM", raising=False)
    tracker = CostTracker(cap_usd=1.0)
    with pytest.raises(LLMNotConfigured, match="ALLOW_REAL_LLM"):
        DeepSeekProvider(
            model="deepseek-flash",
            cost_tracker=tracker,
            api_key="sk-test-not-used",
            base_url="https://api.deepseek.com",
        )


def test_deepseek_requires_openai_when_gates_pass(monkeypatch):
    # Both gates satisfied. If openai is installed, construction succeeds
    # (no call is made here). If not installed, we get LLMNotConfigured
    # about the package. Either way, no network call happens.
    monkeypatch.setenv("ALLOW_REAL_LLM", "1")
    tracker = CostTracker(cap_usd=1.0)
    try:
        DeepSeekProvider(
            model="deepseek-flash",
            cost_tracker=tracker,
            api_key="sk-test-not-used",
            base_url="https://api.deepseek.com",
        )
    except LLMNotConfigured as exc:
        # Acceptable path when 'openai' is not installed.
        assert "openai" in str(exc).lower()
    # Success path simply means construction did not raise. No call was made.


# ---------------------------------------------------------------------------
# get_provider factory
# ---------------------------------------------------------------------------

def test_get_provider_default_is_mock():
    settings = {"max_cost_usd_per_run": 5.0, "model_name": "mock"}
    p = get_provider(settings=settings)
    assert isinstance(p, MockProvider)


def test_get_provider_explicit_mock():
    settings = {"max_cost_usd_per_run": 5.0, "model_name": "mock"}
    p = get_provider("mock", settings=settings)
    assert isinstance(p, MockProvider)


def test_get_provider_unknown_name_raises():
    settings = {"max_cost_usd_per_run": 5.0, "model_name": "mock"}
    with pytest.raises(LLMConfigError, match="Unknown LLM provider"):
        get_provider("nonsense", settings=settings)


def test_get_provider_respects_settings_cap():
    settings = {"max_cost_usd_per_run": 2.5, "model_name": "mock"}
    p = get_provider("mock", settings=settings)
    assert p.cost_tracker.cap_usd == 2.5


def test_get_provider_deepseek_raises_without_allow(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-not-used")
    monkeypatch.delenv("ALLOW_REAL_LLM", raising=False)
    settings = {
        "max_cost_usd_per_run": 1.0,
        "model_name": "deepseek-flash",
        "deepseek_api_key": "sk-test-not-used",
        "deepseek_base_url": "https://api.deepseek.com",
    }
    with pytest.raises(LLMNotConfigured, match="ALLOW_REAL_LLM"):
        get_provider("deepseek", settings=settings)


def test_get_provider_deepseek_raises_without_key(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_LLM", "1")
    settings = {
        "max_cost_usd_per_run": 1.0,
        "model_name": "deepseek-flash",
        "deepseek_api_key": "",
        "deepseek_base_url": "https://api.deepseek.com",
    }
    with pytest.raises(LLMNotConfigured, match="API_KEY"):
        get_provider("deepseek", settings=settings)