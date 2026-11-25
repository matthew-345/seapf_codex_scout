"""N1 tests: keep undated Tier 1 items, cap per source, "unknown" is safe.

No network. No DB. Pure prefilter behaviour.
"""
from __future__ import annotations

from datetime import date

from scout.discovery.base import Candidate
from scout.prefilter import (
    REASON_OUTSIDE_LOOKBACK,
    REASON_UNDATED_CAP_EXCEEDED,
    REASON_UNDATED_NOT_GAZETTE,
    PrefilterDecision,
    _cap_sort_key,
    _date_to_int,
    _is_outside_lookback,
    prefilter,
)

TODAY = date(2026, 11, 18)
GAZETTE_KEYWORDS = ("gazette", "legislation")
POLICY_WORDS = {"policy", "law", "act", "decree"}


def _cand(**overrides) -> Candidate:
    """Build a Candidate. If Candidate has required kwargs I do not know
    about, the test will raise TypeError and we fix one line here."""
    kwargs = dict(
        source_id=1,
        url="https://example.gov.kh/a",
        title="Some neutral title",
        published_at=None,
        discovered_via="rss",
    )
    kwargs.update(overrides)
    return Candidate(**kwargs)


def _src(**overrides) -> dict:
    base = {"tier": "1", "country": "Cambodia", "type": "ministry", "flags": ""}
    base.update(overrides)
    return base


def _run(cands, sources, **overrides):
    kwargs = dict(
        existing_canonical_urls=set(),
        sources_by_id=sources,
        policy_words=POLICY_WORDS,
        lookback_days=14,
        today=TODAY,
        gazette_type_keywords=GAZETTE_KEYWORDS,
        undated_tier1_cap_per_source=40,
    )
    kwargs.update(overrides)
    return prefilter(cands, **kwargs)


# ---------------------------------------------------------------------------
# Core N1 behaviour
# ---------------------------------------------------------------------------

def test_undated_tier1_kept_with_unknown_published_at():
    [d] = _run([_cand()], {1: _src(tier="1")})
    assert d.keep is True
    assert d.reason is None
    assert d.candidate.published_at == "unknown"


def test_undated_tier1_non_gazette_ministry_kept():
    # Was previously dropped as undated_not_gazette; N1 keeps it.
    [d] = _run([_cand()], {1: _src(tier="1", type="Government Ministry")})
    assert d.keep is True


def test_undated_tier2_non_gazette_still_dropped():
    [d] = _run([_cand()], {1: _src(tier="2", type="News outlet")})
    assert d.keep is False
    assert d.reason == REASON_UNDATED_NOT_GAZETTE


def test_undated_tier3_non_gazette_still_dropped():
    [d] = _run([_cand()], {1: _src(tier="3", type="News outlet")})
    assert d.keep is False
    assert d.reason == REASON_UNDATED_NOT_GAZETTE


def test_undated_tier2_gazette_no_policy_word_still_dropped_by_gate10():
    # Preserves pre-N1 behaviour: gazette-type undated Tier 2 falls through
    # gate 9, then is dropped at gate 10 because title has no policy word.
    [d] = _run(
        [_cand(title="Wetlands restoration plan")],
        {1: _src(tier="2", type="Official Gazette")},
    )
    assert d.keep is False
    assert d.reason == "no_policy_words"


# ---------------------------------------------------------------------------
# Per-source cap
# ---------------------------------------------------------------------------

def test_41st_undated_item_from_one_source_filtered():
    cands = [_cand(url=f"https://example.gov.kh/a/{i}") for i in range(41)]
    decisions = _run(cands, {1: _src(tier="1")})
    kept = [d for d in decisions if d.keep]
    dropped = [d for d in decisions if not d.keep]
    assert len(kept) == 40
    assert len(dropped) == 1
    assert dropped[0].reason == REASON_UNDATED_CAP_EXCEEDED


def test_two_sources_have_separate_caps():
    a = [_cand(source_id=1, url=f"https://example.gov.kh/a/{i}") for i in range(45)]
    b = [_cand(source_id=2, url=f"https://example.gov.kh/b/{i}") for i in range(45)]
    decisions = _run(
        a + b,
        {
            1: _src(tier="1", type="ministry"),
            2: _src(tier="1", type="gazette"),
        },
    )
    kept = [d for d in decisions if d.keep]
    dropped = [d for d in decisions if not d.keep]
    assert len(kept) == 80
    assert len(dropped) == 10
    assert all(d.reason == REASON_UNDATED_CAP_EXCEEDED for d in dropped)


def test_cap_disabled_when_None():
    cands = [_cand(url=f"https://example.gov.kh/a/{i}") for i in range(45)]
    decisions = _run(
        cands, {1: _src(tier="1")}, undated_tier1_cap_per_source=None,
    )
    assert all(d.keep for d in decisions)


# ---------------------------------------------------------------------------
# Dated items are unchanged
# ---------------------------------------------------------------------------

def test_old_dated_tier1_still_outside_lookback():
    [d] = _run(
        [_cand(published_at="2025-06-01")],
        {1: _src(tier="1", type="Official Gazette")},
    )
    assert d.keep is False
    assert d.reason == REASON_OUTSIDE_LOOKBACK


def test_in_window_dated_tier1_unchanged():
    [d] = _run([_cand(published_at="2026-11-10")], {1: _src(tier="1")})
    assert d.keep is True
    assert d.candidate.published_at == "2026-11-10"


# ---------------------------------------------------------------------------
# Dedupe: unknown URL not re-counted against the cap on a second run
# ---------------------------------------------------------------------------

def test_unknown_url_seen_second_run_is_dropped_as_duplicate():
    c = _cand(published_at=None)
    decisions = prefilter(
        [c],
        existing_canonical_urls={c.canonical_url},
        sources_by_id={1: _src(tier="1")},
        policy_words=POLICY_WORDS,
        lookback_days=14,
        today=TODAY,
        gazette_type_keywords=GAZETTE_KEYWORDS,
        undated_tier1_cap_per_source=40,
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == "duplicate_of_existing"


# ---------------------------------------------------------------------------
# "unknown" is safe in date helpers
# ---------------------------------------------------------------------------

def test_is_outside_lookback_handles_unknown():
    assert _is_outside_lookback("unknown", TODAY) is False


def test_date_to_int_handles_unknown():
    assert _date_to_int("unknown") is None


def test_cap_sort_key_treats_unknown_as_undated():
    d = PrefilterDecision(
        candidate=_cand(published_at="unknown"), keep=True, reason=None,
    )
    assert _cap_sort_key(d)[0] == 1  # undated bucket