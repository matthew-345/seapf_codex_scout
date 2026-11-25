"""Pass 1 classifier (scout/classify.py).

Takes fetched article text and decides whether the document describes an
adopted, in-scope, significant formal policy action. Returns a Pass1Result.

Rules enforced here:
- Skips (no LLM call): Australia / New Zealand sources, empty or very short
  text (below config min_text_chars).
- Truncates long text to config max_chars_per_article and records truncation.
- Verifies adoption_evidence programmatically against the fetched text
  (whitespace normalisation only). If not found, Pass 1 fails with
  reason adoption_evidence_not_found.
- Passes only if the item is adopted, has at least one criterion met,
  has no exclusion, is temporal_ok, and is in scope.
- Every Pass 1 outcome, pass or fail, carries a machine-readable reason
  so the runner can store it and Matthew can audit what was dropped.

This module does NOT touch the database. The runner writes results and
moves candidate stages.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Optional

from scout.llm import BudgetExceeded, LLMCallError, LLMProvider
from scout.log import get_logger
from scout.evidence import evidence_in_text

logger = get_logger(__name__)

OUT_OF_SCOPE_COUNTRIES = frozenset({"Australia", "New Zealand"})

REQUIRED_KEYS = frozenset(
    {
        "is_adopted_instrument",
        "adoption_evidence",
        "criteria_met",
        "exclusion_triggered",
        "temporal_ok",
        "in_scope_country",
        "rationale",
        "confidence",
    }
)

VALID_CONFIDENCE = frozenset({"High", "Medium", "Low"})

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class Pass1Result:
    candidate_id: int
    passed: bool
    reason: str
    raw_json: Optional[dict]
    model: str
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    truncated: bool = False
    text_chars_sent: int = 0
    evidence_verified: bool = False
    confidence: str = ""
    # N2-E additions:
    input_truncated: bool = False
    chars_sent: int = 0
    chars_total: int = 0
    date_unknown: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm(s: Optional[str]) -> str:
    """Collapse all whitespace runs to a single space and strip."""
    return _WHITESPACE_RE.sub(" ", s or "").strip()


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    return None


def _as_int_list(value: Any) -> Optional[list[int]]:
    """Return a clean list of integers in range 1-6, or None if not a list."""
    if not isinstance(value, list):
        return None
    out: list[int] = []
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            if 1 <= item <= 6 and item not in out:
                out.append(item)
        elif isinstance(item, str) and item.strip().isdigit():
            i = int(item.strip())
            if 1 <= i <= 6 and i not in out:
                out.append(i)
    return out


def _as_str_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s or None
    return None


def _fmt_criteria(schema: dict) -> str:
    lines: list[str] = []
    for i, criterion in enumerate(schema.get("criteria", []), start=1):
        lines.append(f"{i}. {criterion}")
    return "\n".join(lines)


def _fmt_exclusions(rubrics: dict) -> str:
    return "\n".join(f"- {item}" for item in rubrics.get("exclusions", []))


def _substitute(template: str, values: dict[str, str]) -> str:
    """Plain str.replace substitution. Never Python .format()."""
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", val)
    return out


def _skip(candidate_id: int, model: str, version: str, reason: str) -> Pass1Result:
    return Pass1Result(
        candidate_id=candidate_id,
        passed=False,
        reason=reason,
        raw_json=None,
        model=model,
        prompt_version=version,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def classify_candidate(
    *,
    candidate_id: int,
    text: Optional[str],
    source_country: Optional[str],
    source_name: str,
    provider: LLMProvider,
    prompt_template: dict,
    schema: dict,
    rubrics: dict,
    llm_cfg: dict,
) -> Pass1Result:
    """Run Pass 1 for one candidate. Never writes to the database."""
    model = getattr(provider, "model", "unknown")
    version = prompt_template.get("version", "")

    country = (source_country or "").strip()
    if country in OUT_OF_SCOPE_COUNTRIES:
        return _skip(candidate_id, model, version, "skip_out_of_scope_country")

    if text is None or len(text.strip()) < llm_cfg["min_text_chars"]:
        return _skip(candidate_id, model, version, "skip_text_too_short")

    chars_total = len(text)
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

    system = _substitute(
        prompt_template["system"],
        {
            "temporal_scope": schema.get("temporal_scope", ""),
            "criteria": _fmt_criteria(schema),
            "exclusions": _fmt_exclusions(rubrics),
            "adoption_test": (rubrics.get("adoption_test") or "").strip(),
        },
    )
    user = _substitute(prompt_template["user"], {"article_text": sent_text})

    try:
        llm_result = provider.complete_json(system, user)
    except BudgetExceeded:
        raise
    except LLMCallError as exc:
        logger.warning(
            "Pass 1 LLM call failed for candidate %s: %s", candidate_id, exc
        )
        return Pass1Result(
            candidate_id=candidate_id,
            passed=False,
            reason="llm_error",
            raw_json=None,
            model=model,
            prompt_version=version,
            text_chars_sent=chars_sent,
            truncated=input_truncated,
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

    data = llm_result.parsed
    if data is None:
        return Pass1Result(
            passed=False, reason="malformed_json", raw_json=None, **base
        )

    missing = sorted(REQUIRED_KEYS - set(data))
    if missing:
        return Pass1Result(
            passed=False,
            reason=f"malformed_json_missing_keys:{','.join(missing)}",
            raw_json=data,
            **base,
        )

    in_scope = _as_bool(data.get("in_scope_country"))
    is_adopted = _as_bool(data.get("is_adopted_instrument"))
    temporal_ok_raw = data.get("temporal_ok")
    temporal_ok = _as_bool(temporal_ok_raw)
    # FIX A: a missing/null temporal_ok means "date unknown" (allowed).
    # A non-null value that _as_bool cannot parse is malformed.
    temporal_malformed = temporal_ok_raw is not None and temporal_ok is None
    date_unknown = temporal_ok is None

    if in_scope is None or is_adopted is None or temporal_malformed:
        return Pass1Result(
            passed=False, reason="malformed_json_type",
            raw_json=data, **base,
        )

    criteria = _as_int_list(data.get("criteria_met"))
    if criteria is None:
        return Pass1Result(
            passed=False, reason="malformed_json_criteria",
            raw_json=data, **base,
        )

    evidence = _as_str_or_none(data.get("adoption_evidence")) or ""
    exclusion = _as_str_or_none(data.get("exclusion_triggered"))
    # N2-C: mechanical verbatim check on the sent text.
    evidence_verified = evidence_in_text(evidence, sent_text)

    confidence = _as_str_or_none(data.get("confidence")) or ""
    if confidence not in VALID_CONFIDENCE:
        confidence = "Low"

    if in_scope is False:
        passed, reason = False, "out_of_scope_country"
    elif not is_adopted:
        passed, reason = False, "not_adopted"
    elif not evidence:
        passed, reason = False, "no_adoption_evidence"
    elif not evidence_verified:
        passed, reason = False, "adoption_evidence_not_verbatim"
    elif exclusion:
        passed, reason = False, f"exclusion_triggered:{exclusion}"
    elif temporal_ok is False:
        passed, reason = False, "temporal_not_ok"
    elif len(criteria) == 0:
        passed, reason = False, "no_criteria_met"
    else:
        passed, reason = True, "passed"

    # N2-C: attach evidence_check and pipeline_verdict to the stored JSON.
    stored = dict(data)
    stored["evidence_check"] = {
        "adoption": "passed" if evidence_verified else "failed"
    }
    stored["pipeline_verdict"] = {
        "passed": passed,
        "reason": reason,
        "date_unknown": date_unknown,
    }

    return Pass1Result(
        passed=passed,
        reason=reason,
        raw_json=stored,
        evidence_verified=evidence_verified,
        confidence=confidence,
        date_unknown=date_unknown,
        **base,
    )