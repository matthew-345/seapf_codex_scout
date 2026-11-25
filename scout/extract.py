"""Pass 2 extractor (scout/extract.py).

Takes a fetched article that ALREADY passed Pass 1, calls the LLM once,
and returns a validated ExtractResult. Never writes to the database; the
runner (tools/run_classify.py) does that.

Responsibilities:
- Assemble the Pass 2 prompt from config (schema, rubrics, validation).
- Call the provider (mock in tests).
- Enforce vocabularies: any value not in config/schema.yaml is blanked,
  and the field is flagged. A vocab failure forces confidence Low.
- Validate and normalise dates; flag H5 violations but do not blank them.
- Lint policy_title / short_title word counts, summary sentence count,
  summary line breaks, summary assessment words, keywords count.
- Force confidence Low for: any vocab failure, both dates blank,
  missing organization, state-controlled source outside tier 1.
- Emit S2 (assessment words), S3 (state-controlled), S4 (low-confidence
  language), S5 (instrument_type_confidence Low), S6 (keywords count).

Every flag is a structured Flag(code, field, detail). Part 8 will read
these flags; do not change the shape without updating Part 8.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field as dataclass_field
from datetime import date, datetime
from typing import Any, Optional

from scout.llm import BudgetExceeded, LLMCallError, LLMProvider
from scout.log import get_logger
from scout.evidence import evidence_in_text

logger = get_logger(__name__)

# Fields whose values must be exact members of a schema vocabulary.
CONTROLLED_FIELDS = (
    "country",
    "region",
    "editorial_pillar",
    "domain",
    "instrument_type",
)

TOP_LEVEL_VOCAB_FIELDS = CONTROLLED_FIELDS  # sector list treated separately

DATE_FIELDS = ("adoption_date", "implementation_date")
PRECISION_FIELDS = (
    "adoption_date_precision",
    "implementation_date_precision",
)

REQUIRED_KEYS_V1 = frozenset(
    {
        "policy_title",
        "short_title",
        "country",
        "region",
        "organization",
        "editorial_pillar",
        "pillar_reason",
        "domain",
        "instrument_type",
        "instrument_type_confidence",
        "affected_sectors",
        "adoption_date",
        "adoption_date_precision",
        "implementation_date",
        "implementation_date_precision",
        "executive_summary",
        "keywords",
        "original_language_title",
        "official_document_hint",
        "confidence",
    }
)

EXTRA_V2_KEYS = frozenset({
    "adoption_date_evidence",
    "implementation_basis",
    "implementation_date_evidence",
})

# Backward-compat alias: old callers and tests that import REQUIRED_KEYS
# keep working. The runner and _validate_* use the version-aware names above.
REQUIRED_KEYS = REQUIRED_KEYS_V1

VALID_CONFIDENCE = frozenset({"High", "Medium", "Low"})
VALID_PRECISION = frozenset({"", "day", "month"})

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_WHITESPACE_RE = re.compile(r"\s+")
_LINEBREAK_RE = re.compile(r"[\r\n]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_SPLIT_RE = re.compile(r"\s+")


@dataclass
class Flag:
    code: str
    field: str = ""
    detail: str = ""


@dataclass
class ExtractResult:
    candidate_id: int
    ok: bool
    reason: str  # "extracted", "llm_error", "malformed_json",
                 # "malformed_json_missing_keys:<csv>"
    extracted: Optional[dict]
    raw_json: Optional[dict]
    flags: list[Flag] = dataclass_field(default_factory=list)
    confidence: str = ""
    model: str = ""
    prompt_version: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    truncated: bool = False
    text_chars_sent: int = 0
    # N2-E additions:
    input_truncated: bool = False
    chars_sent: int = 0
    chars_total: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = [asdict(f) for f in self.flags]
        return d


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _norm(s: Optional[str]) -> str:
    return _WHITESPACE_RE.sub(" ", s or "").strip()


def _as_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _as_str_list(value: Any) -> Optional[list[str]]:
    if not isinstance(value, list):
        return None
    out: list[str] = []
    for item in value:
        if isinstance(item, str):
            s = item.strip()
            if s:
                out.append(s)
    return out


def _word_count(s: str) -> int:
    return len([w for w in _WORD_SPLIT_RE.split(s.strip()) if w])


def _sentence_count(s: str) -> int:
    if not s.strip():
        return 0
    parts = [p for p in _SENTENCE_SPLIT_RE.split(s.strip()) if p.strip()]
    return len(parts)


def _validate_iso_date(value: str) -> bool:
    if not value:
        return True
    if not _DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _substitute(template: str, values: dict[str, str]) -> str:
    """Plain str.replace. Never Python .format()."""
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", val)
    return out


def _format_vocab(items: list) -> str:
    return "\n".join(f"- {item}" for item in items)


def _blank_if_not_in_vocab(value: str, allowed: list[str]) -> tuple[str, bool]:
    """Return (value_or_blank, was_valid). Exact match required."""
    if not value:
        return "", True
    if value in allowed:
        return value, True
    return "", False


def _lint_assessment(text: str, words: list[str]) -> list[str]:
    """Case-insensitive word-boundary matches. Returns matched words."""
    if not text or not words:
        return []
    matches: list[str] = []
    lower = text.lower()
    for w in words:
        w_norm = w.strip().lower()
        if not w_norm:
            continue
        # Word-boundary check via regex on the normalised list item.
        if re.search(r"\b" + re.escape(w_norm) + r"\b", lower):
            matches.append(w_norm)
    return matches


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

def _assemble_prompts(
    *,
    prompt_template: dict,
    schema: dict,
    rubrics: dict,
    validation: dict,
    article_text: str,
) -> tuple[str, str]:
    vocab = schema["vocabularies"]
    h7 = validation["hard_rules"]["H7"]

    values = {
        "countries": _format_vocab(vocab["countries"]),
        "regions": _format_vocab(vocab["regions"]),
        "pillars": _format_vocab(vocab["pillars"]),
        "domains": _format_vocab(vocab["domains"]),
        "instrument_types": _format_vocab(vocab["instrument_types"]),
        "affected_sectors": _format_vocab(vocab["affected_sectors"]),
        "pillar_rubric": (rubrics.get("pillar_rubric") or "").strip(),
        "instrument_type_guidance": (
            rubrics.get("instrument_type_guidance") or ""
        ).strip(),
        "summary_rule": (rubrics.get("summary_rule") or "").strip(),
        "field_rules": (rubrics.get("field_rules") or "").strip(),
        "max_policy_title_words": str(h7["max_policy_title_words"]),
        "max_short_title_words": str(h7["max_short_title_words"]),
        "summary_min_sentences": str(h7["summary_min_sentences"]),
        "summary_max_sentences": str(h7["summary_max_sentences"]),
        "assessment_words_inline": ", ".join(validation["assessment_words"]),
        "keywords_min": "3",
        "keywords_max": "5",
    }

    system = _substitute(prompt_template["system"], values)
    user_values = {"article_text": article_text}
    user = _substitute(prompt_template["user"], user_values)
    return system, user


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_candidate(
    *,
    candidate_id: int,
    text: str,
    source_language: Optional[str],
    source_state_controlled: Optional[int],
    source_tier: Optional[str],
    provider: LLMProvider,
    prompt_template: dict,
    schema: dict,
    rubrics: dict,
    validation: dict,
    llm_cfg: dict,
) -> ExtractResult:
    """Run Pass 2 for one candidate that has already passed Pass 1."""
    model = getattr(provider, "model", "unknown")
    version = prompt_template.get("version", "")

    chars_total = len(text or "")
    sent_text = text
    max_chars = (
        llm_cfg.get("max_chars_per_article")
        or llm_cfg.get("max_input_chars")
        or 12000
    )
    input_truncated = False
    if len(sent_text) > max_chars:
        cut = sent_text[:max_chars]
        window_start = max(0, max_chars - 200)
        tail = cut[window_start:]
        last_ws_offset = max(
            tail.rfind(" "), tail.rfind("\n"),
            tail.rfind("\t"), tail.rfind("\r"),
        )
        if last_ws_offset >= 0:
            sent_text = cut[: window_start + last_ws_offset]
        else:
            sent_text = cut
        input_truncated = True
    chars_sent = len(sent_text)

    system, user = _assemble_prompts(
        prompt_template=prompt_template,
        schema=schema,
        rubrics=rubrics,
        validation=validation,
        article_text=sent_text,
    )

    try:
        llm_result = provider.complete_json(system, user)
    except BudgetExceeded:
        raise
    except LLMCallError as exc:
        logger.warning(
            "Pass 2 LLM call failed for candidate %s: %s", candidate_id, exc
        )
        return ExtractResult(
            candidate_id=candidate_id,
            ok=False,
            reason="llm_error",
            extracted=None,
            raw_json=None,
            model=model,
            prompt_version=version,
            truncated=input_truncated,
            text_chars_sent=chars_sent,
            input_truncated=input_truncated,
            chars_sent=chars_sent,
            chars_total=chars_total,
        )

    base = dict(
        candidate_id=candidate_id,
        model=model,
        prompt_version=version,
        input_tokens=llm_result.input_tokens,
        output_tokens=llm_result.output_tokens,
        cost_usd=llm_result.estimated_cost,
        truncated=input_truncated,
        text_chars_sent=chars_sent,
        input_truncated=input_truncated,
        chars_sent=chars_sent,
        chars_total=chars_total,
    )

    raw = llm_result.parsed
    if raw is None:
        return ExtractResult(
            ok=False, reason="malformed_json", extracted=None,
            raw_json=None, **base,
        )

    # N2-B: version-aware required keys.
    required = REQUIRED_KEYS_V1
    if version.startswith("pass2_v2"):
        required = REQUIRED_KEYS_V1 | EXTRA_V2_KEYS
    missing = sorted(required - set(raw))
    if missing:
        return ExtractResult(
            ok=False,
            reason=f"malformed_json_missing_keys:{','.join(missing)}",
            extracted=None,
            raw_json=raw,
            **base,
        )

    extracted, flags, confidence = _validate_and_normalise(
        raw=raw,
        schema=schema,
        validation=validation,
        source_language=source_language,
        source_state_controlled=source_state_controlled,
        source_tier=source_tier,
        sent_text=sent_text,  # N2-C
    )

    return ExtractResult(
        ok=True,
        reason="extracted",
        extracted=extracted,
        raw_json=raw,
        flags=flags,
        confidence=confidence,
        **base,
    )


# ---------------------------------------------------------------------------
# Validation and normalisation
# ---------------------------------------------------------------------------

def _validate_and_normalise(
    *,
    raw: dict,
    schema: dict,
    validation: dict,
    source_language: Optional[str],
    source_state_controlled: Optional[int],
    source_tier: Optional[str],
    sent_text: str = ""
) -> tuple[dict, list[Flag], str]:
    vocab = schema["vocabularies"]
    h7 = validation["hard_rules"]["H7"]
    flags: list[Flag] = []
    out: dict[str, Any] = {}

    # ----- strings: strip, keep as "" if non-string -----------------------
    for k in (
        "policy_title",
        "short_title",
        "organization",
        "pillar_reason",
        "original_language_title",
        "keywords",
    ):
        out[k] = _as_str(raw.get(k))

    # ----- controlled scalar fields --------------------------------------
    for f in CONTROLLED_FIELDS:
        value = _as_str(raw.get(f))
        allowed = vocab[_vocab_key_for(f)]
        cleaned, ok = _blank_if_not_in_vocab(value, allowed)
        out[f] = cleaned
        if not ok:
            flags.append(Flag(
                code=f"blanked:{f}", field=f, detail=f"value={value!r}"
            ))

    # ----- affected_sectors (list of controlled values) ------------------
    sector_values = _as_str_list(raw.get("affected_sectors"))
    if sector_values is None:
        sector_values = []
        flags.append(Flag(
            code="affected_sectors_not_list", field="affected_sectors",
            detail=f"got={type(raw.get('affected_sectors')).__name__}",
        ))
    allowed_sectors = vocab["affected_sectors"]
    cleaned_sectors: list[str] = []
    for s in sector_values:
        if s in allowed_sectors:
            cleaned_sectors.append(s)
        else:
            flags.append(Flag(
                code="blanked:affected_sectors", field="affected_sectors",
                detail=f"value={s!r}",
            ))
    out["affected_sectors"] = cleaned_sectors

    # ----- dates and precision ------------------------------------------
    today_iso = date.today().isoformat()
    for f in DATE_FIELDS:
        value = _as_str(raw.get(f))
        if value and not _validate_iso_date(value):
            flags.append(Flag(
                code=f"invalid_date:{f}", field=f, detail=f"value={value!r}"
            ))
            out[f] = ""
        else:
            out[f] = value

    for f, dfield in zip(PRECISION_FIELDS, DATE_FIELDS):
        value = _as_str(raw.get(f))
        if value not in VALID_PRECISION:
            flags.append(Flag(
                code=f"invalid_date_precision:{f}", field=f,
                detail=f"value={value!r}",
            ))
            out[f] = ""
            continue
        out[f] = value
        if value == "month" and out[dfield]:
            if not out[dfield].endswith("-01"):
                flags.append(Flag(
                    code=f"date_precision_mismatch:{dfield}",
                    field=dfield,
                    detail=f"precision=month but day != 01",
                ))

    # H5: adoption not after implementation, not in future.
    ad = out["adoption_date"]
    im = out["implementation_date"]
    if ad and im and ad > im:
        flags.append(Flag(
            code="H5:adoption_after_implementation",
            field="adoption_date", detail=f"{ad} > {im}",
        ))
    if ad and ad > today_iso:
        flags.append(Flag(
            code="H5:adoption_in_future",
            field="adoption_date", detail=f"{ad} > {today_iso}",
        ))
    if im and im > today_iso:
        flags.append(Flag(
            code="H5:implementation_in_future",
            field="implementation_date", detail=f"{im} > {today_iso}",
        ))

    # ----- executive_summary --------------------------------------------
    summary_raw = raw.get("executive_summary")
    summary = _as_str(summary_raw) if isinstance(summary_raw, str) else ""
    if _LINEBREAK_RE.search(summary):
        flags.append(Flag(
            code="summary_has_linebreak", field="executive_summary",
        ))
        summary = _LINEBREAK_RE.sub(" ", summary)
        summary = _WHITESPACE_RE.sub(" ", summary).strip()
    out["executive_summary"] = summary

    n_sent = _sentence_count(summary)
    if n_sent and (
        n_sent < h7["summary_min_sentences"]
        or n_sent > h7["summary_max_sentences"]
    ):
        flags.append(Flag(
            code="H7:summary_sentence_count", field="executive_summary",
            detail=f"count={n_sent}",
        ))

    matched = _lint_assessment(summary, validation["assessment_words"])
    if matched:
        flags.append(Flag(
            code="S2", field="executive_summary",
            detail=f"assessment_words={','.join(matched)}",
        ))

    # ----- title word counts --------------------------------------------
    title_words = _word_count(out["policy_title"])
    if title_words > h7["max_policy_title_words"]:
        flags.append(Flag(
            code="H7:policy_title_words", field="policy_title",
            detail=f"count={title_words}",
        ))
    short_words = _word_count(out["short_title"])
    if short_words > h7["max_short_title_words"]:
        flags.append(Flag(
            code="H7:short_title_words", field="short_title",
            detail=f"count={short_words}",
        ))

    # ----- keywords count ------------------------------------------------
    kw_parts = [p.strip() for p in out["keywords"].split(",") if p.strip()]
    if len(kw_parts) < 3 or len(kw_parts) > 5:
        flags.append(Flag(
            code="S6", field="keywords", detail=f"count={len(kw_parts)}",
        ))

    # ----- instrument_type_confidence ------------------------------------
    itc = _as_str(raw.get("instrument_type_confidence"))
    if itc not in VALID_CONFIDENCE:
        flags.append(Flag(
            code="invalid_confidence:instrument_type_confidence",
            field="instrument_type_confidence", detail=f"value={itc!r}",
        ))
        itc = "Low"
    out["instrument_type_confidence"] = itc
    if itc == "Low":
        flags.append(Flag(
            code="S5", field="instrument_type_confidence",
        ))

    # ----- official_document_hint ---------------------------------------
    hint_raw = raw.get("official_document_hint")
    if isinstance(hint_raw, dict):
        hint = {
            "instrument_title": _as_str(hint_raw.get("instrument_title")),
            "number": _as_str(hint_raw.get("number")),
            "issuing_body": _as_str(hint_raw.get("issuing_body")),
        }
    else:
        hint = {"instrument_title": "", "number": "", "issuing_body": ""}
        flags.append(Flag(
            code="official_document_hint_not_object",
            field="official_document_hint",
        ))
    out["official_document_hint"] = hint

    # ----- N2-C: date evidence check (v2 only) ---------------------------
    evidence_flags: list[str] = []
    if "adoption_date_evidence" in raw:
        adoption_date_evidence = _as_str(raw.get("adoption_date_evidence"))
        if out["adoption_date"] and not adoption_date_evidence:
            evidence_flags.append("adoption_date_without_evidence")
            out["adoption_date"] = ""
            out["adoption_date_precision"] = ""
        elif out["adoption_date"] and not evidence_in_text(
            adoption_date_evidence, sent_text
        ):
            evidence_flags.append("adoption_date_evidence_not_verbatim")
            out["adoption_date"] = ""
            out["adoption_date_precision"] = ""

    if "implementation_basis" in raw:
        basis = _as_str(raw.get("implementation_basis"))
        impl_evidence = _as_str(raw.get("implementation_date_evidence"))
        if basis == "immediate" or basis == "not_stated":
            out["implementation_date"] = ""
            out["implementation_date_precision"] = ""
        elif basis == "stated_date":
            if out["implementation_date"] and not impl_evidence:
                evidence_flags.append(
                    "implementation_date_without_evidence"
                )
                out["implementation_date"] = ""
                out["implementation_date_precision"] = ""
            elif out["implementation_date"] and not evidence_in_text(
                impl_evidence, sent_text
            ):
                evidence_flags.append(
                    "implementation_date_evidence_not_verbatim"
                )
                out["implementation_date"] = ""
                out["implementation_date_precision"] = ""
        else:
            evidence_flags.append(f"invalid_implementation_basis:{basis!r}")

    if evidence_flags:
        out["evidence_flags"] = evidence_flags

    # ----- soft flag S4: low-confidence source language -----------------
    lang = (source_language or "").strip().lower()
    if lang and lang in {x.lower() for x in validation["low_confidence_languages"]}:
        flags.append(Flag(
            code="S4", field="source_language", detail=f"lang={lang}",
        ))

    # ----- soft flag S3: state-controlled source ------------------------
    sc = bool(source_state_controlled)
    if sc:
        flags.append(Flag(
            code="S3", field="source_state_controlled",
            detail=f"tier={source_tier}",
        ))

    # ----- confidence ---------------------------------------------------
    base_conf = _as_str(raw.get("confidence"))
    if base_conf not in VALID_CONFIDENCE:
        base_conf = "Low"

    forced_low = _compute_forced_low(
        out=out, flags=flags, source_state_controlled=sc,
        source_tier=source_tier,
    )
    final_conf = "Low" if forced_low else base_conf
    out["confidence"] = final_conf

    return out, flags, final_conf


def _vocab_key_for(field: str) -> str:
    return {
        "country": "countries",
        "region": "regions",
        "editorial_pillar": "pillars",
        "domain": "domains",
        "instrument_type": "instrument_types",
    }[field]


def _compute_forced_low(
    *,
    out: dict,
    flags: list[Flag],
    source_state_controlled: bool,
    source_tier: Optional[str],
) -> bool:
    codes = {f.code for f in flags}
    for f in CONTROLLED_FIELDS:
        if f"blanked:{f}" in codes:
            return True
    if "blanked:affected_sectors" in codes:
        return True
    if not out["adoption_date"] and not out["implementation_date"]:
        return True
    if not out["organization"]:
        return True
    if source_state_controlled and source_tier != "1":
        return True
    # N2-C: any evidence failure forces Low.
    if out.get("evidence_flags"):
        return True
    return False