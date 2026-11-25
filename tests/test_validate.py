"""Tests for scout/validate.py.

Seeded bad rows live in tests/seeded_bad/fixtures.py (Python dicts, not YAML).
Each bad row is the clean control with exactly one change.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from seeded_bad.fixtures import (  # noqa: E402
    BAD_ROWS,
    CONTROL_TODAY,
    build_clean_row,
    build_context,
)
from scout.validate import (  # noqa: E402
    build_context as vc_build_context,
    load_validation_config,
    validate_row,
)

_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "config" / "schema.yaml"


def _load_schema():
    with open(_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _vocab():
    return _load_schema().get("vocabularies") or {}


def _run(row, *, config=None, ctx_kwargs=None):
    vocab = _vocab()
    ctx = build_context(vocab, **(ctx_kwargs or {}))
    return validate_row(
        row,
        ctx,
        config=config if config is not None else load_validation_config(),
        today=CONTROL_TODAY,
    )


def _codes(result, kind):
    key = "hard_failures" if kind == "hard" else "soft_flags"
    return {f["code"] for f in result[key]}


# ---------------------------------------------------------------------------
# Control row
# ---------------------------------------------------------------------------

def test_control_row_is_clean():
    row = build_clean_row(_vocab())
    res = _run(row)
    assert res["hard_failures"] == [], res["hard_failures"]
    assert res["soft_flags"] == [], res["soft_flags"]
    assert res["blocked"] is False
    assert res["confidence"] == "High"
    assert res["confidence_changed"] is False


def test_control_uses_real_vocab_values():
    vocab = _vocab()
    row = build_clean_row(vocab)
    assert row["country"] in vocab["countries"]
    assert row["region"] in vocab["regions"]
    assert row["pillar"] in vocab["pillars"]
    assert row["domain"] in vocab["domains"]
    assert row["instrument_type"] in vocab["instrument_types"]
    # Vocab quirk present in the real schema:
    if any("Defence" in t for t in vocab["instrument_types"]):
        assert "Defence" in row["instrument_type"]


# ---------------------------------------------------------------------------
# Seeded bad rows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,overrides,code,is_hard,extra_ctx",
    BAD_ROWS,
    ids=[r[0] for r in BAD_ROWS],
)
def test_seeded_bad_row_produces_expected_code(
    name, overrides, code, is_hard, extra_ctx
):
    row = {**build_clean_row(_vocab()), **overrides}
    res = _run(row, ctx_kwargs=extra_ctx)
    hard = _codes(res, "hard")
    soft = _codes(res, "soft")
    assert code in (hard | soft), f"{name}: expected {code}, got hard={hard} soft={soft}"
    if is_hard:
        assert res["blocked"] is True, f"{name}: expected blocked"
    else:
        assert res["blocked"] is False, f"{name}: should be soft, not blocked"
        assert res["confidence"] == "Low"
        assert res["confidence_changed"] is True


def test_gate_effectiveness_hard_rows_all_blocked():
    """Every hard seeded row must be blocked. Prints the count."""
    hard_rows = [r for r in BAD_ROWS if r[3]]
    vocab = _vocab()
    control = build_clean_row(vocab)
    cfg = load_validation_config()
    blocked = 0
    for name, overrides, code, is_hard, extra_ctx in hard_rows:
        row = {**control, **overrides}
        ctx = build_context(vocab, **extra_ctx)
        res = validate_row(row, ctx, config=cfg, today=CONTROL_TODAY)
        if res["blocked"]:
            blocked += 1
        else:
            print(f"NOT BLOCKED: {name} (expected {code})")
    print(f"gate effectiveness: {blocked}/{len(hard_rows)} hard seeded rows blocked")
    assert blocked == len(hard_rows)


# ---------------------------------------------------------------------------
# H2 domain variants
# ---------------------------------------------------------------------------

def test_h2_unknown_domain_soft_when_learning_mode_on():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://unknown.example.org/x"
    cfg = load_validation_config()
    cfg["learning_mode"]["enabled"] = True
    res = _run(row, config=cfg)
    assert res["blocked"] is False
    assert "S7" in _codes(res, "soft")


def test_h2_unknown_domain_blocked_when_learning_mode_off():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://unknown.example.org/x"
    cfg = load_validation_config()
    cfg["learning_mode"]["enabled"] = False
    res = _run(row, config=cfg)
    assert res["blocked"] is True
    assert "H2" in _codes(res, "hard")


def test_h2_override_reason_passes_unknown_domain():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://unknown.example.org/x"
    row["override_reason"] = "Approved by editor after manual review"
    res = _run(row)
    assert res["blocked"] is False
    assert "H2" not in _codes(res, "hard")
    assert "S7" not in _codes(res, "soft")


def test_h2_subdomain_of_official_passes():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://x.official.gov.example/act/1"
    res = _run(row)
    assert res["blocked"] is False


def test_h2_www_removed_before_matching():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://www.official.gov.example/act/1"
    res = _run(row)
    assert res["blocked"] is False


def test_h2_lookalike_host_does_not_match():
    row = build_clean_row(_vocab())
    row["official_source_url"] = "https://notofficial.gov.example/x"
    cfg = load_validation_config()
    cfg["learning_mode"]["enabled"] = False
    res = _run(row, config=cfg)
    assert res["blocked"] is True
    assert "H2" in _codes(res, "hard")


# ---------------------------------------------------------------------------
# H3 evidence
# ---------------------------------------------------------------------------

def test_h3_evidence_verified_and_present_passes():
    row = build_clean_row(_vocab())
    res = _run(row)
    assert "H3" not in _codes(res, "hard")


@pytest.mark.parametrize(
    "overrides",
    [
        {"adoption_evidence": ""},
        {"adoption_evidence_verified": False},
        {"adoption_evidence": "", "adoption_evidence_verified": False},
    ],
)
def test_h3_failures(overrides):
    row = {**build_clean_row(_vocab()), **overrides}
    res = _run(row)
    assert "H3" in _codes(res, "hard")


# ---------------------------------------------------------------------------
# H4 basis / date selection
# ---------------------------------------------------------------------------

def test_h4_uses_adoption_when_basis_immediate():
    row = build_clean_row(_vocab())
    row["implementation_basis"] = "immediate"
    row["implementation_date"] = ""
    row["adoption_date"] = "2025-12-31"
    res = _run(row)
    # adoption 2025-12-31 is before the window → H4 fires.
    assert "H4" in _codes(res, "hard")


def test_h4_uses_implementation_when_basis_blank_but_date_filled():
    row = build_clean_row(_vocab())
    row["implementation_basis"] = ""
    row["implementation_date"] = "2026-06-01"
    row["adoption_date"] = "2025-06-01"
    res = _run(row)
    # adoption is before 2026 but implementation is inside window → H4 OK.
    assert "H4" not in _codes(res, "hard")


# ---------------------------------------------------------------------------
# H5 date strictness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "value",
    ["2026-02-30", "26-01-01", "2026-1-5", "not-a-date", "2026/01/01"],
)
def test_h5_rejects_bad_dates(value):
    row = build_clean_row(_vocab())
    row["implementation_date"] = value
    row["adoption_date"] = "2026-01-15"
    res = _run(row)
    assert "H5" in _codes(res, "hard")


def test_h5_today_argument_controls_future_test():
    row = build_clean_row(_vocab())
    row["adoption_date"] = "2026-07-01"
    row["implementation_date"] = "2026-08-01"
    # With today=2026-06-01 the adoption is in the future.
    res_future = _run(row)
    assert "H5" in _codes(res_future, "hard")
    # With today=2026-09-01 it is in the past.
    vocab = _vocab()
    ctx = build_context(vocab)
    res_past = validate_row(
        row, ctx, config=load_validation_config(), today=date(2026, 9, 1)
    )
    assert "H5" not in _codes(res_past, "hard")


# ---------------------------------------------------------------------------
# H7 sentence counting
# ---------------------------------------------------------------------------

def test_sentence_count_does_not_split_on_no_abbreviation():
    row = build_clean_row(_vocab())
    row["executive_summary"] = (
        "The Assembly passed Law No. 12 of 2026. "
        "It takes effect in May. "
        "The Ministry will implement it."
    )
    res = _run(row)
    assert "H7" not in _codes(res, "hard"), res["hard_failures"]


def test_sentence_count_does_not_split_inside_numbers():
    row = build_clean_row(_vocab())
    row["executive_summary"] = (
        "Spending rises to 3.5 billion in 2026. "
        "The 2026.01.15 budget is approved. "
        "It takes effect next quarter."
    )
    res = _run(row)
    assert "H7" not in _codes(res, "hard"), res["hard_failures"]


# ---------------------------------------------------------------------------
# S1 thresholds
# ---------------------------------------------------------------------------

def test_s1_silent_below_threshold():
    row = build_clean_row(_vocab())
    res = _run(row, ctx_kwargs={"approved_count": 5})
    assert "S1" not in _codes(res, "soft")


def test_s1_fires_at_threshold_for_unseen_pair():
    row = build_clean_row(_vocab())
    res = _run(row, ctx_kwargs={"approved_count": 25})
    assert "S1" in _codes(res, "soft")
    assert res["blocked"] is False
    assert res["confidence"] == "Low"


def test_s1_silent_when_pair_is_approved():
    vocab = _vocab()
    row = build_clean_row(vocab)
    pair = (row["pillar"], row["domain"])
    res = _run(
        row,
        ctx_kwargs={
            "approved_count": 25,
            "approved_pairs": {pair},
        },
    )
    assert "S1" not in _codes(res, "soft")


# ---------------------------------------------------------------------------
# Confidence monotonicity
# ---------------------------------------------------------------------------

def test_confidence_never_raised():
    vocab = _vocab()
    row = build_clean_row(vocab)
    row["confidence"] = "Low"
    res = validate_row(
        row,
        build_context(vocab),
        config=load_validation_config(),
        today=CONTROL_TODAY,
    )
    # A clean row with Low input must stay Low, not be raised.
    assert res["hard_failures"] == []
    assert res["soft_flags"] == []
    assert res["confidence"] == "Low"
    assert res["confidence_changed"] is False


def test_confidence_lowered_by_soft_flag():
    vocab = _vocab()
    row = build_clean_row(vocab)
    row["keywords"] = "one, two"
    res = validate_row(
        row,
        build_context(vocab),
        config=load_validation_config(),
        today=CONTROL_TODAY,
    )
    assert res["confidence"] == "Low"
    assert res["confidence_changed"] is True


def test_confidence_invalid_input_treated_as_low():
    vocab = _vocab()
    row = build_clean_row(vocab)
    row["confidence"] = "Certain"  # not a valid label
    res = validate_row(
        row,
        build_context(vocab),
        config=load_validation_config(),
        today=CONTROL_TODAY,
    )
    assert res["confidence"] == "Low"


# ---------------------------------------------------------------------------
# Non-mutation
# ---------------------------------------------------------------------------

def test_inputs_are_not_mutated():
    vocab = _vocab()
    row = build_clean_row(vocab)
    original_row = {k: (list(v) if isinstance(v, list) else v) for k, v in row.items()}
    ctx = build_context(vocab)
    original_ctx = {
        "official_domains": set(ctx["official_domains"]),
        "news_domains": set(ctx["news_domains"]),
        "approved_pairs": set(ctx["approved_pairs"]),
        "approved_count": ctx["approved_count"],
    }
    validate_row(row, ctx, config=load_validation_config(), today=CONTROL_TODAY)
    assert row == original_row
    assert ctx["official_domains"] == original_ctx["official_domains"]
    assert ctx["news_domains"] == original_ctx["news_domains"]
    assert ctx["approved_pairs"] == original_ctx["approved_pairs"]
    assert ctx["approved_count"] == original_ctx["approved_count"]


# ---------------------------------------------------------------------------
# Config is actually read
# ---------------------------------------------------------------------------

def test_title_max_words_is_read_from_config():
    vocab = _vocab()
    row = build_clean_row(vocab)  # 6-word title
    cfg = load_validation_config()
    cfg["title_max_words"] = 3
    res = _run(row, config=cfg)
    assert "H7" in _codes(res, "hard")


def test_learning_mode_false_in_config_blocks_unknown():
    # Same row, config flag flipped
    vocab = _vocab()
    row = build_clean_row(vocab)
    row["official_source_url"] = "https://unknown.example.org/x"
    cfg_on = load_validation_config()
    cfg_on["learning_mode"]["enabled"] = True
    res_on = _run(row, config=cfg_on)
    assert res_on["blocked"] is False
    cfg_off = load_validation_config()
    cfg_off["learning_mode"]["enabled"] = False
    res_off = _run(row, config=cfg_off)
    assert res_off["blocked"] is True


# ---------------------------------------------------------------------------
# Defensive: bad input must not raise
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_row", [None, {}, [], "string", 42])
def test_bad_row_inputs_do_not_raise(bad_row):
    vocab = _vocab()
    ctx = build_context(vocab)
    res = validate_row(
        bad_row, ctx, config=load_validation_config(), today=CONTROL_TODAY
    )
    assert isinstance(res, dict)
    assert res["blocked"] is True  # blank row cannot pass H1..H7


@pytest.mark.parametrize("bad_ctx", [None, {}, [], "string", 42])
def test_bad_context_inputs_do_not_raise(bad_ctx):
    vocab = _vocab()
    row = build_clean_row(vocab)
    res = validate_row(
        row, bad_ctx, config=load_validation_config(), today=CONTROL_TODAY
    )
    assert isinstance(res, dict)


def test_wrong_types_for_each_field_do_not_raise():
    row = build_clean_row(_vocab())
    row["country"] = {"not": "a string"}
    row["affected_sectors"] = 42
    row["adoption_date"] = 12345
    row["keywords"] = None
    row["executive_summary"] = {"not": "a string"}
    res = _run(row)
    assert isinstance(res, dict)


# ---------------------------------------------------------------------------
# build_context public helper
# ---------------------------------------------------------------------------

def test_public_build_context_normalises_domains():
    ctx = vc_build_context(
        vocab={"countries": ["X"]},
        official_domains=["https://www.Official.Gov.Example/", "plain.example"],
        news_domains=["news.example.com"],
        approved_pairs=[("P", "D")],
        approved_count=7,
    )
    assert "official.gov.example" in ctx["official_domains"]
    assert "plain.example" in ctx["official_domains"]
    assert ctx["approved_count"] == 7
    assert ("P", "D") in ctx["approved_pairs"]