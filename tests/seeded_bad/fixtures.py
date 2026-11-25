"""Seeded fixtures for tests/test_validate.py.

Fixtures are Python dicts (NOT YAML): cleaner to override one field at a time
and no risk of YAML type coercion.

build_clean_row(vocab) builds a row that passes every hard rule and every soft
rule. BAD_ROWS lists single-change variants of that control row.

Every row uses real vocabulary values pulled from config/schema.yaml at test
time, so the fixtures never go stale if the vocab changes.
"""
from __future__ import annotations

from datetime import date


CONTROL_TODAY = date(2026, 6, 1)


def _pick(vocab, key, needle=None):
    values = vocab.get(key) or []
    if needle:
        for v in values:
            if needle in v:
                return v
    return values[0] if values else ""


def build_clean_row(vocab):
    """A row that passes H1-H7 and emits no S1-S7 flags."""
    country = _pick(vocab, "countries")
    region = _pick(vocab, "regions")
    pillar = _pick(vocab, "pillars")
    domain = _pick(vocab, "domains")
    # Prefer the real 'Defence / Security Pact' value if present (vocab quirk).
    itype = (
        _pick(vocab, "instrument_types", needle="Defence")
        or _pick(vocab, "instrument_types")
    )
    sector = _pick(vocab, "affected_sectors")
    return {
        "policy_title": "National Energy Transition Framework Act 2026",
        "short_title": "Energy Framework Act",
        "country": country,
        "region": region,
        "organization": "Ministry of Energy",
        "pillar": pillar,
        "domain": domain,
        "instrument_type": itype,
        "affected_sectors": [sector],
        "adoption_date": "2026-03-01",
        "implementation_date": "2026-06-01",
        "implementation_basis": "stated_date",
        "executive_summary": (
            "The National Assembly adopted the Energy Transition Framework Act "
            "on 1 March 2026. The Act establishes a national energy planning "
            "office and an annual reporting requirement. It takes effect on "
            "1 June 2026."
        ),
        "keywords": "energy, transition, assembly",
        "official_source_url": "https://official.gov.example/act/2026-01",
        "override_reason": "",
        "adoption_evidence": (
            "The National Assembly adopted the Energy Transition Framework Act "
            "on 1 March 2026."
        ),
        "adoption_evidence_verified": True,
        "source_language": "en",
        "source_tier": "1",
        "state_controlled": False,
        "corroborated": True,
        "confidence": "High",
        "pillar_reason": "The Act sets national energy policy direction.",
        "instrument_type_confidence": "High",
    }


def build_context(
    vocab,
    *,
    official_domains=None,
    news_domains=None,
    approved_pairs=None,
    approved_count=0,
):
    return {
        "vocab": vocab,
        "official_domains": set(official_domains or {"official.gov.example"}),
        "news_domains": set(news_domains or {"news.example.com"}),
        "approved_pairs": set(approved_pairs or set()),
        "approved_count": approved_count,
    }


# Each entry: (name, overrides, expected_code, is_hard, extra_context_kwargs)
BAD_ROWS = [
    # H2 – news site as official source
    ("news_url", {"official_source_url": "https://news.example.com/story"}, "H2", True, {}),
    # H3 – adoption evidence missing / unverified
    ("evidence_empty", {"adoption_evidence": ""}, "H3", True, {}),
    ("evidence_unverified", {"adoption_evidence_verified": False}, "H3", True, {}),
    # H1 – near-miss vocabulary values
    ("vocab_defense_misspell", {"instrument_type": "Defense / Security Pact"}, "H1", True, {}),
    ("vocab_lowercase_pillar", {"pillar": "economics"}, "H1", True, {}),
    ("vocab_bad_country", {"country": "Australia"}, "H1", True, {}),
    # S1 – approved_count >= 20 and pair unseen (handled specially in the test)
    ("s1_unseen_pair", {}, "S1", False, {"approved_count": 25}),
    # H4 – implementation date before the 2026 window
    ("impl_2025", {"implementation_date": "2025-12-31", "adoption_date": "2025-12-01"}, "H4", True, {}),
    # H5 – date integrity
    ("adopt_after_impl", {"adoption_date": "2026-07-01", "implementation_date": "2026-06-01"}, "H5", True, {}),
    ("adopt_future", {"adoption_date": "2026-07-01"}, "H5", True, {}),
    ("impl_bad_calendar", {"implementation_date": "2026-02-30"}, "H5", True, {}),
    ("impl_short_form", {"implementation_date": "26-01-01"}, "H5", True, {}),
    # H6 – multi-value / blank
    ("two_pillars", {"pillar": ["Society & Identity", "Economics"]}, "H6", True, {}),
    ("blank_domain", {"domain": ""}, "H6", True, {}),
    # H7 – length and summary shape
    ("title_16_words", {"policy_title": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"}, "H7", True, {}),
    ("short_8_words", {"short_title": "one two three four five six seven eight"}, "H7", True, {}),
    ("summary_2_sentences", {"executive_summary": "One. Two."}, "H7", True, {}),
    ("summary_6_sentences", {"executive_summary": "One. Two. Three. Four. Five. Six."}, "H7", True, {}),
    ("summary_newline", {"executive_summary": "One sentence.\nTwo sentences.\nThree sentences."}, "H7", True, {}),
    # S2 – assessment word
    ("summary_landmark", {"executive_summary": "The landmark Act was adopted. It creates a new agency. It starts on 1 June 2026."}, "S2", False, {}),
    # S3, S4, S5, S6
    ("state_uncorroborated", {"state_controlled": True, "corroborated": False}, "S3", False, {}),
    ("low_resource_language", {"source_language": "km"}, "S4", False, {}),
    ("instrument_type_low_conf", {"instrument_type_confidence": "Low"}, "S5", False, {}),
    ("keywords_2", {"keywords": "energy, transition"}, "S6", False, {}),
    # S7 – unknown official domain while learning mode is on
    ("unknown_domain_learning", {"official_source_url": "https://unknown.example.org/x"}, "S7", False, {}),
]