"""Rule-based validator for Codex Scout (no DB, no network, no LLM).

Public API
----------
    validate_row(row, context, config=None, today=None) -> dict
    load_validation_config(path=None) -> dict
    build_context(vocab, official_domains, news_domains,
                  approved_pairs=None, approved_count=0) -> dict

Rules
-----
H1  Vocabulary match. Country, Region, Pillar, Domain, Instrument Type and every
    Affected Sector must match config/schema.yaml exactly (case-sensitive). Blanks
    are reported under H6, not H1.
H2  Official source. URL must be http/https with a host. Host must equal or be a
    subdomain of an entry in context["official_domains"], unless override_reason
    is non-empty. News and known-unofficial hosts always fail. Unknown hosts are
    soft (S7) while learning_mode is on, hard (H2) when off.
H3  Adoption evidence must be non-empty AND adoption_evidence_verified is True.
H4  2026 window. With implementation_basis == "stated_date" test implementation_date;
    with "immediate", "not_stated", or blank test adoption_date (unless basis is
    blank and implementation_date is filled). The tested date must be >= window_start.
H5  Dates must be real YYYY-MM-DD; adoption must not be after implementation and
    must not be after today.
H6  Pillar, Domain, Instrument Type must each be non-blank and single-valued.
    A value that exactly matches a vocab entry is always single (even with a slash).
H7  Policy Title <= title_max_words; Short Title <= short_title_max_words;
    Executive Summary 3-5 sentences and no line-break characters.
S1  (pillar, domain) not seen in approved rows (only after s1_min_approved_rows).
S2  Executive Summary contains assessment/praise language.
S3  state_controlled True and corroborated is not True.
S4  source_language in low_resource_languages.
S5  instrument_type_confidence == "Low".
S6  Keyword count outside [keywords_min, keywords_max], or a keyword starts with "#".
S7  Unknown official domain while learning_mode.enabled.

The function never raises on bad row/context input: bad shapes are treated as blank
and reported by the rules. It is deterministic and does not mutate its arguments.

Sentence counting limitation
----------------------------
Sentences end at . ! ? 。 only when followed by whitespace or end of text. Endings
whose preceding token is in sentence_abbreviations are ignored. Dots between digits
("3.5", "2026.01.15") do not split. This is a heuristic, not a full tokenizer.
"""
from __future__ import annotations

import difflib
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml

VALID_CONFIDENCE = frozenset({"High", "Medium", "Low"})
LOW_LABEL = "Low"

_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "validation.yaml"
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LINEBREAK_RE = re.compile(r"[\n\r\u2028\u2029]")
_TERMINAL_END_RE = re.compile(r"(?<=[.!?。])\s+")
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_validation_config(path=None) -> dict:
    """Load and normalise config/validation.yaml.

    Accepts both the legacy shape (learning_mode bool, low_confidence_languages,
    hard_rules.H7.max_*) and the new validator shape. Missing keys get safe
    defaults so the validator can run against an older config.
    """
    p = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _normalise_config(raw)


def _normalise_config(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raw = {}
    out = dict(raw)

    lm = out.get("learning_mode")
    if isinstance(lm, bool):
        out["learning_mode"] = {
            "enabled": lm, "note": "", "started": None, "ended": None,
        }
    elif isinstance(lm, dict):
        out["learning_mode"] = {
            "enabled": bool(lm.get("enabled", False)),
            "note": lm.get("note", ""),
            "started": lm.get("started"),
            "ended": lm.get("ended"),
        }
    else:
        out["learning_mode"] = {
            "enabled": False, "note": "", "started": None, "ended": None,
        }

    out.setdefault("today_override", None)

    if "window_start" not in out:
        h4 = ((out.get("hard_rules") or {}).get("H4") or {})
        out["window_start"] = h4.get("window_start") or "2026-01-01"

    h7 = ((out.get("hard_rules") or {}).get("H7") or {})

    def _int(key_top: str, key_h7: Optional[str], default: int) -> int:
        v = out.get(key_top)
        if v is None and key_h7 is not None:
            v = h7.get(key_h7)
        try:
            return int(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    out["title_max_words"] = _int("title_max_words", "max_policy_title_words", 15)
    out["short_title_max_words"] = _int("short_title_max_words", "max_short_title_words", 7)
    out["summary_min_sentences"] = _int("summary_min_sentences", "summary_min_sentences", 3)
    out["summary_max_sentences"] = _int("summary_max_sentences", "summary_max_sentences", 5)
    out["keywords_min"] = _int("keywords_min", None, 3)
    out["keywords_max"] = _int("keywords_max", None, 5)
    out["s1_min_approved_rows"] = _int("s1_min_approved_rows", None, 20)

    lrl = out.get("low_resource_languages")
    if lrl is None:
        lrl = out.get("low_confidence_languages") or []
    out["low_resource_languages"] = [str(x).lower() for x in lrl if x]

    out["sentence_abbreviations"] = [
        str(x) for x in (out.get("sentence_abbreviations") or []) if x
    ]
    out["assessment_words"] = [
        str(x) for x in (out.get("assessment_words") or []) if x
    ]
    out["known_unofficial_domains"] = [
        str(x).lower()
        for x in (out.get("known_unofficial_domains") or [])
        if x
    ]
    out.setdefault("rules", {})
    out.setdefault("field_map", {})
    return out


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def build_context(
    vocab: dict,
    official_domains,
    news_domains,
    approved_pairs=None,
    approved_count=0,
) -> dict:
    """Build the context dict consumed by validate_row.

    All domain inputs are normalised to bare lower-case hosts (scheme stripped,
    leading 'www.' stripped, trailing '/' stripped) so validate_row can compare
    with urlparse.
    """
    return {
        "vocab": vocab if isinstance(vocab, dict) else {},
        "official_domains": {_norm_domain(x) for x in (official_domains or []) if x} - {""},
        "news_domains": {_norm_domain(x) for x in (news_domains or []) if x} - {""},
        "approved_pairs": {
            (str(p), str(d)) for (p, d) in (approved_pairs or set()) if p and d
        },
        "approved_count": int(approved_count or 0),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate_row(
    row: dict,
    context: dict,
    config: Optional[dict] = None,
    today: Optional[date] = None,
) -> dict:
    """Run every rule against one row. Never raises on bad row/context input."""
    row_safe = _coerce_row(row)
    ctx_safe = _coerce_context(context)
    cfg = _coerce_config(config)
    if today is None:
        today = _today_from_config(cfg)

    hard: list[dict] = []
    soft: list[dict] = []
    vocab = ctx_safe["vocab"]

    _check_H1(row_safe, vocab, hard)
    _check_H2(row_safe, ctx_safe, cfg, hard, soft)
    _check_H3(row_safe, hard)
    _check_H4(row_safe, cfg, hard)
    _check_H5(row_safe, today, hard)
    _check_H6(row_safe, vocab, hard)
    _check_H7(row_safe, cfg, hard)
    _check_S1(row_safe, ctx_safe, cfg, soft)
    _check_S2(row_safe, cfg, soft)
    _check_S3(row_safe, soft)
    _check_S4(row_safe, cfg, soft)
    _check_S5(row_safe, soft)
    _check_S6(row_safe, cfg, soft)

    input_conf = row_safe.get("confidence")
    if not isinstance(input_conf, str) or input_conf not in VALID_CONFIDENCE:
        input_conf = LOW_LABEL
    forced_low = bool(hard) or bool(soft)
    final_conf = LOW_LABEL if forced_low else input_conf

    return {
        "blocked": bool(hard),
        "hard_failures": hard,
        "soft_flags": soft,
        "confidence": final_conf,
        "confidence_changed": final_conf != input_conf,
        "learning_mode": bool(cfg["learning_mode"]["enabled"]),
        "checked_at": today.isoformat(),
    }


# ---------------------------------------------------------------------------
# Input coercion
# ---------------------------------------------------------------------------

def _coerce_row(row: Any) -> dict:
    if not isinstance(row, dict):
        return {}
    return dict(row)


def _coerce_context(ctx: Any) -> dict:
    if not isinstance(ctx, dict):
        ctx = {}
    v = ctx.get("vocab")
    return {
        "vocab": v if isinstance(v, dict) else {},
        "official_domains": {str(x) for x in (ctx.get("official_domains") or ()) if x},
        "news_domains": {str(x) for x in (ctx.get("news_domains") or ()) if x},
        "approved_pairs": {
            (str(p), str(d)) for (p, d) in (ctx.get("approved_pairs") or ())
            if p and d
        },
        "approved_count": _safe_int(ctx.get("approved_count"), 0),
    }


def _coerce_config(config: Any) -> dict:
    if config is None:
        return load_validation_config()
    if isinstance(config, dict):
        return _normalise_config(config)
    return load_validation_config()


def _today_from_config(config: dict) -> date:
    ov = config.get("today_override")
    if isinstance(ov, date):
        return ov
    if isinstance(ov, str) and _DATE_RE.match(ov):
        try:
            return date.fromisoformat(ov)
        except ValueError:
            pass
    return date.today()


def _safe_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# H1 – vocabulary
# ---------------------------------------------------------------------------

def _check_H1(row: dict, vocab: dict, hard: list[dict]) -> None:
    pairs = (
        ("country", "countries"),
        ("region", "regions"),
        ("pillar", "pillars"),
        ("domain", "domains"),
        ("instrument_type", "instrument_types"),
    )
    for field, key in pairs:
        allowed = vocab.get(key) or []
        v = _scalar(row.get(field))
        if v is None:
            continue  # multi-value: H6 reports
        v = v.strip()
        if not v:
            continue  # blank: H6 reports
        if v in allowed:
            continue
        msg = f"{field} {v!r} is not in the vocabulary"
        close = _closest(v, allowed)
        if close:
            msg += f" (closest: {close!r})"
        _fail(hard, "H1", field, msg)

    allowed_s = vocab.get("affected_sectors") or []
    for s in _split_sectors(row.get("affected_sectors"), allowed_s):
        if s in allowed_s:
            continue
        msg = f"affected sector {s!r} is not in the vocabulary"
        close = _closest(s, allowed_s)
        if close:
            msg += f" (closest: {close!r})"
        _fail(hard, "H1", "affected_sectors", msg)


# ---------------------------------------------------------------------------
# H2 / S7 – official source
# ---------------------------------------------------------------------------

def _check_H2(row, context, config, hard, soft) -> None:
    url = _as_str(row.get("official_source_url")).strip()
    override = _as_str(row.get("override_reason")).strip()

    if not url:
        _fail(hard, "H2", "official_source_url", "needs an official source URL")
        return
    host = _bare_host(url)
    if not host:
        _fail(
            hard, "H2", "official_source_url",
            f"{url!r} is not an http(s) URL with a host",
        )
        return
    if override:
        return

    news = context.get("news_domains") or set()
    unofficial = {
        _norm_domain(d) for d in (config.get("known_unofficial_domains") or [])
    } - {""}
    official = context.get("official_domains") or set()

    if _host_in(host, news) or _host_in(host, unofficial):
        _fail(
            hard, "H2", "official_source_url",
            f"{host!r} is a news site or a known-unofficial domain",
        )
        return

    if _host_in(host, official):
        return

    if bool((config.get("learning_mode") or {}).get("enabled")):
        _flag(
            soft, "S7", "official_source_url",
            f"{host!r} is not on the official-domain list "
            f"(learning mode is on, so this is a soft flag)",
        )
        return

    _fail(
        hard, "H2", "official_source_url",
        f"{host!r} is not on the official-domain list",
    )


# ---------------------------------------------------------------------------
# H3 – adoption evidence
# ---------------------------------------------------------------------------

def _check_H3(row, hard) -> None:
    evidence = _as_str(row.get("adoption_evidence")).strip()
    verified = row.get("adoption_evidence_verified") is True
    problems = []
    if not evidence:
        problems.append("adoption evidence is empty")
    if not verified:
        problems.append("adoption evidence is not verified against the source text")
    if problems:
        _fail(hard, "H3", "adoption_evidence", "; ".join(problems))


# ---------------------------------------------------------------------------
# H4 – 2026 window
# ---------------------------------------------------------------------------

def _check_H4(row, config, hard) -> None:
    basis = _as_str(row.get("implementation_basis")).strip()
    impl = _as_str(row.get("implementation_date")).strip()
    adopt = _as_str(row.get("adoption_date")).strip()

    if basis == "stated_date":
        test = impl
    elif basis in ("immediate", "not_stated", ""):
        if basis == "" and impl:
            test = impl
        else:
            test = adopt
    else:
        test = adopt  # unknown basis: fall back to adoption date

    if not test:
        _fail(hard, "H4", "implementation_date",
              "no usable date to test the 2026 window")
        return
    if not _is_valid_date(test):
        _fail(hard, "H4", "implementation_date",
              f"{test!r} is not a valid YYYY-MM-DD date to test the 2026 window")
        return
    window = _as_str(config.get("window_start")).strip() or "2026-01-01"
    if test < window:
        _fail(hard, "H4", "implementation_date",
              f"{test} is before the 2026 window start {window}")


# ---------------------------------------------------------------------------
# H5 – date integrity
# ---------------------------------------------------------------------------

def _check_H5(row, today: date, hard) -> None:
    adopt = _as_str(row.get("adoption_date")).strip()
    impl = _as_str(row.get("implementation_date")).strip()

    for field, v in (("adoption_date", adopt), ("implementation_date", impl)):
        if v and not _is_valid_date(v):
            _fail(hard, "H5", field, f"{v!r} is not a valid YYYY-MM-DD date")

    if _is_valid_date(adopt) and _is_valid_date(impl) and adopt > impl:
        _fail(hard, "H5", "adoption_date",
              f"adoption date {adopt} is after implementation date {impl}")

    if _is_valid_date(adopt) and adopt > today.isoformat():
        _fail(hard, "H5", "adoption_date",
              f"adoption date {adopt} is after today {today.isoformat()}")


# ---------------------------------------------------------------------------
# H6 – single values
# ---------------------------------------------------------------------------

def _check_H6(row, vocab, hard) -> None:
    for field, key in (
        ("pillar", "pillars"),
        ("domain", "domains"),
        ("instrument_type", "instrument_types"),
    ):
        allowed = vocab.get(key) or []
        msg = _single_violation(field, row.get(field), allowed)
        if msg:
            _fail(hard, "H6", field, msg)


def _single_violation(field, value, allowed) -> Optional[str]:
    if isinstance(value, list):
        if len(value) > 1:
            return f"{field} has {len(value)} values, expected exactly one"
        if len(value) == 1:
            value = value[0]
        else:
            return f"{field} is blank"
    if value is None or isinstance(value, (dict, set, tuple)):
        return f"{field} is blank"
    s = value if isinstance(value, str) else str(value)
    s = s.strip()
    if not s:
        return f"{field} is blank"
    if s in allowed:
        return None
    for sep in (",", ";", "|", " and "):
        if sep in s:
            return f"{field} contains {sep!r}, expected exactly one value"
    return None


# ---------------------------------------------------------------------------
# H7 – lengths and summary shape
# ---------------------------------------------------------------------------

def _check_H7(row, config, hard) -> None:
    title = _as_str(row.get("policy_title")).strip()
    short = _as_str(row.get("short_title")).strip()
    summary = _as_str(row.get("executive_summary"))

    max_title = int(config.get("title_max_words", 15))
    max_short = int(config.get("short_title_max_words", 7))
    lo = int(config.get("summary_min_sentences", 3))
    hi = int(config.get("summary_max_sentences", 5))

    if not title:
        _fail(hard, "H7", "policy_title", "policy title is blank")
    else:
        n = _word_count(title)
        if n > max_title:
            _fail(hard, "H7", "policy_title",
                  f"policy title has {n} words, limit {max_title}")

    if not short:
        _fail(hard, "H7", "short_title", "short title is blank")
    else:
        n = _word_count(short)
        if n > max_short:
            _fail(hard, "H7", "short_title",
                  f"short title has {n} words, limit {max_short}")

    if _LINEBREAK_RE.search(summary):
        _fail(hard, "H7", "executive_summary",
              "executive summary contains a line break")

    n = _count_sentences(summary, config.get("sentence_abbreviations") or [])
    if n < lo or n > hi:
        _fail(hard, "H7", "executive_summary",
              f"executive summary has {n} sentences, expected {lo}-{hi}")


def _word_count(s: str) -> int:
    return len([w for w in (s or "").split() if w])


def _count_sentences(text: str, abbreviations) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    s = _DECIMAL_DOT_RE.sub("\x00", text)
    for abbr in abbreviations or []:
        if not abbr:
            continue
        pat = r"(?<![\w])" + re.escape(abbr) + r"(?![\w])"
        s = re.sub(pat, abbr.replace(".", "\x00"), s)
    parts = [p for p in _TERMINAL_END_RE.split(s) if p.strip()]
    return len(parts)


# ---------------------------------------------------------------------------
# S1 – unapproved pairing
# ---------------------------------------------------------------------------

def _check_S1(row, context, config, soft) -> None:
    threshold = int(config.get("s1_min_approved_rows", 20))
    if int(context.get("approved_count") or 0) < threshold:
        return
    pillar = _scalar(row.get("pillar"))
    domain = _scalar(row.get("domain"))
    if pillar is None or domain is None:
        return
    pillar = pillar.strip()
    domain = domain.strip()
    if not pillar or not domain:
        return
    if (pillar, domain) in (context.get("approved_pairs") or set()):
        return
    _flag(soft, "S1", "pillar",
          f"pillar {pillar!r} + domain {domain!r} has not been approved before")


# ---------------------------------------------------------------------------
# S2 – assessment language
# ---------------------------------------------------------------------------

def _check_S2(row, config, soft) -> None:
    summary = _as_str(row.get("executive_summary"))
    if not summary:
        return
    low = summary.lower()
    found = []
    for w in config.get("assessment_words") or []:
        wl = w.strip().lower()
        if not wl:
            continue
        if re.search(r"\b" + re.escape(wl) + r"\b", low):
            found.append(wl)
    if found:
        _flag(soft, "S2", "executive_summary",
              "assessment language found: " + ", ".join(found[:5]))


# ---------------------------------------------------------------------------
# S3 – state-controlled uncorroborated
# ---------------------------------------------------------------------------

def _check_S3(row, soft) -> None:
    if row.get("state_controlled") is True and row.get("corroborated") is not True:
        _flag(soft, "S3", "state_controlled",
              "state-controlled source but this row is not corroborated")


# ---------------------------------------------------------------------------
# S4 – low-resource language
# ---------------------------------------------------------------------------

def _check_S4(row, config, soft) -> None:
    lang = _as_str(row.get("source_language")).strip().lower()
    if not lang:
        return
    allowed = {x.lower() for x in (config.get("low_resource_languages") or [])}
    if lang in allowed:
        _flag(soft, "S4", "source_language",
              f"source language {lang!r} is low-resource")


# ---------------------------------------------------------------------------
# S5 – instrument_type_confidence Low
# ---------------------------------------------------------------------------

def _check_S5(row, soft) -> None:
    itc = row.get("instrument_type_confidence")
    if isinstance(itc, str) and itc.strip() == "Low":
        _flag(soft, "S5", "instrument_type_confidence",
              "extractor confidence in the Instrument Type is Low")


# ---------------------------------------------------------------------------
# S6 – keywords
# ---------------------------------------------------------------------------

def _check_S6(row, config, soft) -> None:
    kws = _split_keywords(row.get("keywords"))
    lo = int(config.get("keywords_min", 3))
    hi = int(config.get("keywords_max", 5))
    problems = []
    if len(kws) < lo:
        problems.append(f"only {len(kws)} keywords (min {lo})")
    if len(kws) > hi:
        problems.append(f"{len(kws)} keywords (max {hi})")
    hashes = [k for k in kws if k.startswith("#")]
    if hashes:
        problems.append("hashtags found: " + ", ".join(hashes[:5]))
    if problems:
        _flag(soft, "S6", "keywords", "; ".join(problems))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fail(hard: list, code: str, field: str, message: str) -> None:
    hard.append({"code": code, "field": field, "message": message})


def _flag(soft: list, code: str, field: str, message: str) -> None:
    soft.append({"code": code, "field": field, "message": message})


def _as_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return ""


def _scalar(v: Any):
    if isinstance(v, list):
        if len(v) == 1:
            return "" if v[0] is None else str(v[0])
        return None
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float, bool)):
        return str(v)
    return ""


def _norm_domain(d: Any) -> str:
    if not isinstance(d, str):
        return ""
    s = d.strip().lower()
    if "://" in s:
        s = _bare_host(s) or ""
    if s.startswith("www."):
        s = s[4:]
    return s.rstrip("/")


def _bare_host(url: Any) -> str:
    if not isinstance(url, str):
        return ""
    s = url.strip()
    if not s:
        return ""
    try:
        p = urlparse(s)
    except Exception:
        return ""
    if p.scheme not in ("http", "https"):
        return ""
    h = (p.hostname or "").lower()
    if h.startswith("www."):
        h = h[4:]
    return h


def _host_in(host: str, domains) -> bool:
    if not host:
        return False
    for d in domains or ():
        if not d:
            continue
        if host == d or host.endswith("." + d):
            return True
    return False


def _is_valid_date(s: Any) -> bool:
    if not isinstance(s, str) or not _DATE_RE.match(s):
        return False
    try:
        date.fromisoformat(s)
    except ValueError:
        return False
    return True


def _split_sectors(v: Any, allowed) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if x is not None and str(x).strip()]
    if not isinstance(v, str) or not v.strip():
        return []
    s = v.strip()
    # If no vocab entry contains a comma, plain comma-split is unambiguous.
    if not any("," in a for a in (allowed or [])):
        return [c.strip() for c in s.split(",") if c.strip()]
    # Longest-first greedy extraction against the vocab list.
    result: list[str] = []
    remaining = s
    for entry in sorted(allowed, key=len, reverse=True):
        while entry in remaining:
            result.append(entry)
            remaining = remaining.replace(entry, "\x00", 1)
    for chunk in remaining.split(","):
        c = chunk.replace("\x00", "").strip()
        if c:
            result.append(c)
    return result


def _split_keywords(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if x is not None and str(x).strip()]
    if isinstance(v, str):
        return [c.strip() for c in v.split(",") if c.strip()]
    return []


def _closest(value: str, allowed) -> Optional[str]:
    if not allowed:
        return None
    try:
        m = difflib.get_close_matches(value, list(allowed), n=1, cutoff=0.5)
        return m[0] if m else None
    except Exception:
        return None