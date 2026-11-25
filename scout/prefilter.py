"""Prefilter for Codex Scout.

Applies the cheap, deterministic gates to a batch of Candidates before any
LLM call, any fetch, any DB write. Returns one PrefilterDecision per
candidate, in input order.

Gates (in this order; first failure wins)
-----------------------------------------
 1. Source is out_of_scope.
 2. Source is a duplicate (is_duplicate_of is not NULL).
 3. Source country is Australia or New Zealand.
 4. Same canonical_url already seen earlier in this batch.
 5. Same canonical_url already exists in the candidates table.
 6. URL path contains a whole path segment on the url_skip_patterns list
    (reason url_pattern_skip).
 7. If the candidate's source is in this run's untrustworthy_sources set,
    its published_at is treated as None for gates 8 and 9 (reason: not a
    drop by itself; the candidate falls through to the undated rule).
 8. published_at is older than (today - lookback_days) and usable.
 9. Candidate is now undated AND the source's type does not contain a
    gazette/legislation keyword (reason undated_not_gazette).
10. Source tier is not "1", the source is not an inbox candidate, and the
    candidate title contains no policy word from config/policy_words.yaml
    (reason no_policy_words).
11. Per-source cap: if one source contributes more than per_source_cap
    kept candidates to this batch, extras are dropped (reason
    over_source_cap). When over cap, kept candidates are chosen by:
    dated first (newest date first), then undated, ties broken by URL
    ascending. The set chosen is deterministic, so the same items are kept
    every run.

Inbox candidates (source_id is None or discovered_via == "inbox") only go
through gates 4 and 5. Rationale: the reviewer explicitly pasted them;
automated gates on age, headline vocabulary, URL patterns and per-source
caps would silently drop the user's own input. The classifier downstream
still decides whether the item is a real policy action.

Gates 4 and 5 are enforced by canonical_url, which strips utm_source /
utm_medium / utm_campaign and other tracking parameters via
scout.urlutil.normalize_url.

Gate 7 (untrustworthy date) is computed by the pipeline. It applies when a
single source contributes at least N candidates in one batch and at least
P percent of them share the same published_at date. Thresholds live in
config/prefilter.yaml. The candidate's stored published_at is left as the
source reported it; only the gating decision uses the nulled value.

Gate 9 (gazette check) matches gazette/legislation keywords as WHOLE WORDS
against the source's `type` column only. The source's name is not consulted.
Keywords live in config/prefilter.yaml.

Gate 10 uses multilingual policy words. ASCII words are matched with
whole-word boundaries (case-insensitive). Non-ASCII words (Thai, Khmer,
Lao, Burmese) are matched as substrings, because those scripts do not use
spaces between words and \\b would never match.

Gate 11 (per-source cap) is applied last, after all other gates, and only
sorts within a source's kept set when that source's kept count exceeds
per_source_cap. Non-capped sources keep their input order.

Collision handling
------------------
If two candidates share a canonical_url and would both be kept, whichever
appears first in the input list wins; the other is dropped as
duplicate_in_run. To preserve source provenance (tier, country, source_id),
the pipeline should pass source candidates first, then inbox candidates.

Pure function
-------------
This module reads no .env, touches no database, and makes no network calls.
The pipeline loads config and queries existing_canonical_urls from the
candidates table, then calls prefilter(candidates, ...) with those inputs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any, Mapping
from urllib.parse import urlparse

from scout.discovery.base import (
    Candidate,
    is_duplicate,
    is_out_of_scope,
    read_field,
    source_country,
    source_tier,
)


# Countries outside Codex Scout scope. No record may ever be created for them,
# even if a misconfigured source slips through the registry.
EXCLUDED_COUNTRIES: frozenset[str] = frozenset({"australia", "new zealand"})

# Stable reason strings, surfaced to logs and the candidates.failure_reason
# column. Downstream tools can group by these.
REASON_SOURCE_OUT_OF_SCOPE = "source_out_of_scope"
REASON_SOURCE_IS_DUPLICATE = "source_is_duplicate"
REASON_OUT_OF_SCOPE_COUNTRY = "out_of_scope_country"
REASON_DUPLICATE_IN_RUN = "duplicate_in_run"
REASON_DUPLICATE_OF_EXISTING = "duplicate_of_existing"
REASON_OUTSIDE_LOOKBACK = "outside_lookback"
REASON_NO_POLICY_WORDS = "no_policy_words"
REASON_URL_PATTERN_SKIP = "url_pattern_skip"
REASON_UNDATED_NOT_GAZETTE = "undated_not_gazette"
REASON_OVER_SOURCE_CAP = "over_source_cap"
REASON_UNDATED_CAP = "undated_cap"
REASON_UNDATED_CAP_EXCEEDED = "undated_cap_exceeded"


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

@dataclass
class PrefilterDecision:
    """Outcome of prefilter for one candidate."""

    candidate: Candidate
    keep: bool
    reason: str | None  # None when keep is True

    def __post_init__(self) -> None:
        if self.keep and self.reason is not None:
            raise ValueError("keep=True must have reason=None")
        if not self.keep and not self.reason:
            raise ValueError("keep=False must have a non-empty reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep": self.keep,
            "reason": self.reason,
            "candidate": self.candidate.to_dict(),
        }


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def flatten_policy_words(config: Mapping[str, Any]) -> set[str]:
    """Return a flat set of policy words from config/policy_words.yaml.

    The config file's structure is `languages: {code: [word, ...], ...}`.
    This helper concatenates all languages into one set, ready for
    prefilter(). Empty strings and non-string entries are skipped.
    """
    languages = config.get("languages") or {}
    if not isinstance(languages, Mapping):
        return set()
    out: set[str] = set()
    for words in languages.values():
        if not isinstance(words, list):
            continue
        for w in words:
            if not w or not isinstance(w, str):
                continue
            stripped = w.strip()
            if stripped:
                out.add(stripped)
    return out


def count_reasons(decisions: list[PrefilterDecision]) -> dict[str, int]:
    """Return a mapping of reason string to drop count for this batch.

    Only keep=False decisions are counted. Keys are the reason constants
    defined above. Used by the pipeline to populate the run report without
    having to know the reason set in advance.
    """
    counts: dict[str, int] = {}
    for d in decisions:
        if d.keep:
            continue
        r = d.reason or "unknown"
        counts[r] = counts.get(r, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_ASCII_WORD_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _ascii_word_pattern(word: str) -> re.Pattern[str]:
    cached = _ASCII_WORD_RE_CACHE.get(word)
    if cached is None:
        cached = re.compile(r"\b" + re.escape(word) + r"\b")
        _ASCII_WORD_RE_CACHE[word] = cached
    return cached


def _contains_policy_word(title: str, words: set[str]) -> bool:
    """True when `title` contains at least one policy word from `words`."""
    if not title or not words:
        return False
    lower = title.lower()
    for word in words:
        wl = word.lower()
        if not wl:
            continue
        if wl.isascii():
            if _ascii_word_pattern(wl).search(lower):
                return True
        else:
            # Non-Latin scripts (Thai, Khmer, Lao, Burmese) do not use
            # spaces between words; \b would never match, so substring
            # is the only workable test.
            if wl in lower:
                return True
    return False


def _is_inbox(candidate: Candidate) -> bool:
    return candidate.source_id is None or candidate.discovered_via == "inbox"


def _is_outside_lookback(
    published_at: str | None, cutoff: date
) -> bool:
    """True when published_at is older than cutoff. None passes."""
    if not published_at:
        return False
    try:
        d = datetime.strptime(published_at, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return False
    return d < cutoff


def _url_matches_skip_pattern(
    url: str, patterns: tuple[str, ...]
) -> bool:
    """True when any whole path segment of `url` is in `patterns`.

    Matching is case-insensitive and applies to whole segments only, so
    the pattern "kurs" does not match "/kursus/". Query string and
    fragment are ignored.
    """
    if not patterns or not url:
        return False
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    path = parsed.path or ""
    segments = [s.lower() for s in path.split("/") if s]
    if not segments:
        return False
    pattern_set = {p.lower() for p in patterns if p}
    if not pattern_set:
        return False
    for seg in segments:
        if seg in pattern_set:
            return True
    return False


def _source_is_gazette_type(
    source_type: str | None, keywords: tuple[str, ...]
) -> bool:
    """True when source_type contains any gazette keyword as a whole word.

    Case-insensitive. Whole-word matching, so "legal" does not match
    "paralegal" and "gazette" does not match "gazetted". Only the
    sources.type column is consulted; the source name is ignored.
    """
    if not source_type or not keywords:
        return False
    lower = source_type.lower()
    for kw in keywords:
        kl = kw.lower()
        if not kl:
            continue
        if _ascii_word_pattern(kl).search(lower):
            return True
    return False


def _date_to_int(published_at: str | None) -> int | None:
    """Parse YYYY-MM-DD to an int YYYYMMDD. Return None when unparseable."""
    if not published_at:
        return None
    try:
        return int(published_at.replace("-", ""))
    except (ValueError, AttributeError):
        return None


def _cap_sort_key(decision: PrefilterDecision) -> tuple:
    """Sort key for the per-source cap: dated first (newest date first),
    then undated, ties broken by URL ascending."""
    pub = decision.candidate.published_at
    date_int = _date_to_int(pub)
    if date_int is not None:
        return (0, -date_int, decision.candidate.url)
    return (1, 0, decision.candidate.url)


def _apply_per_source_cap(
    decisions: list[PrefilterDecision], cap: int
) -> list[PrefilterDecision]:
    """Rewrite any over-cap kept decisions as over_source_cap drops.

    Inbox candidates (source_id is None) are exempt. Preserves the input
    order of `decisions`; only membership of the kept set changes.
    """
    if cap is None or cap < 1:
        return decisions

    kept_indices_by_source: dict[int, list[int]] = {}
    for i, d in enumerate(decisions):
        if not d.keep:
            continue
        sid = d.candidate.source_id
        if sid is None:
            continue
        kept_indices_by_source.setdefault(sid, []).append(i)

    for sid, indices in kept_indices_by_source.items():
        if len(indices) <= cap:
            continue
        ordered = sorted(indices, key=lambda i: _cap_sort_key(decisions[i]))
        for i in ordered[cap:]:
            decisions[i] = PrefilterDecision(
                candidate=decisions[i].candidate,
                keep=False,
                reason=REASON_OVER_SOURCE_CAP,
            )
    return decisions


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def prefilter(
    candidates: list[Candidate],
    *,
    existing_canonical_urls: set[str],
    sources_by_id: Mapping[int, Mapping[str, Any]],
    policy_words: set[str],
    lookback_days: int,
    today: date | None = None,
    untrustworthy_sources: set[int] | None = None,
    gazette_type_keywords: tuple[str, ...] = (),
    per_source_cap: int | None = None,
    url_skip_patterns: tuple[str, ...] = (),
    # N1: cap on undated Tier 1 candidates per source per run.
    # None disables. Default 40 matches spec; pipeline passes config value.
    undated_tier1_cap_per_source: int | None = 40,
) -> list[PrefilterDecision]:
    """Apply the prefilter gates. Returns one decision per input candidate.

    Parameters
    ----------
    (existing parameters unchanged; add:)

    undated_tier1_cap_per_source
        N1: Maximum undated Tier 1 candidates kept per source per run.
        Over-cap candidates are filtered with reason
        "undated_cap_exceeded" (they still get a candidates row with
        stage='filtered'). None disables. Undated Tier 2/3 behaviour is
        unchanged.
    """
    if today is None:
        today = date.today()
    cutoff = today - timedelta(days=max(0, int(lookback_days)))
    untrustworthy = set(untrustworthy_sources or ())
    gazette_keywords = tuple(gazette_type_keywords or ())
    url_patterns = tuple(url_skip_patterns or ())

    decisions: list[PrefilterDecision] = []
    seen_canonical: set[str] = set()
    # N1: how many undated Tier 1 candidates we have kept per source so far.
    undated_tier1_kept_by_source: dict[int, int] = {}

    for cand in candidates:
        canonical = cand.canonical_url

        # ------------------------------------------------------------------
        # Inbox path: only dedupe gates apply. (UNCHANGED.)
        # ------------------------------------------------------------------
        if _is_inbox(cand):
            if canonical in seen_canonical:
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False, reason=REASON_DUPLICATE_IN_RUN,
                ))
                continue
            if canonical in existing_canonical_urls:
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False,
                    reason=REASON_DUPLICATE_OF_EXISTING,
                ))
                continue
            seen_canonical.add(canonical)
            decisions.append(PrefilterDecision(
                candidate=cand, keep=True, reason=None,
            ))
            continue

        # ------------------------------------------------------------------
        # Registered-source path.
        # ------------------------------------------------------------------
        source = (
            sources_by_id.get(cand.source_id) if cand.source_id else None
        )

        # Gates 1-3: source-level skips. (UNCHANGED.)
        if source is not None:
            if is_out_of_scope(source):
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False,
                    reason=REASON_SOURCE_OUT_OF_SCOPE,
                ))
                continue
            if is_duplicate(source):
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False,
                    reason=REASON_SOURCE_IS_DUPLICATE,
                ))
                continue
            country = (source_country(source) or "").lower()
            if country in EXCLUDED_COUNTRIES:
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False,
                    reason=REASON_OUT_OF_SCOPE_COUNTRY,
                ))
                continue

        # Gates 4-5: dedupe. (UNCHANGED.)
        if canonical in seen_canonical:
            decisions.append(PrefilterDecision(
                candidate=cand, keep=False, reason=REASON_DUPLICATE_IN_RUN,
            ))
            continue
        if canonical in existing_canonical_urls:
            decisions.append(PrefilterDecision(
                candidate=cand, keep=False,
                reason=REASON_DUPLICATE_OF_EXISTING,
            ))
            continue

        # Gate 6: URL path-segment skip patterns. (UNCHANGED.)
        if _url_matches_skip_pattern(cand.url, url_patterns):
            decisions.append(PrefilterDecision(
                candidate=cand, keep=False,
                reason=REASON_URL_PATTERN_SKIP,
            ))
            continue

        # Gate 7: untrustworthy-date nullification. (UNCHANGED.)
        effective_published_at = cand.published_at
        if cand.source_id is not None and cand.source_id in untrustworthy:
            effective_published_at = None

        # Gate 8: lookback window. (UNCHANGED.)
        # NOTE: "unknown" and any non-ISO string fall through this gate
        # (strptime raises ValueError → returns False). Not dropped.
        if _is_outside_lookback(effective_published_at, cutoff):
            decisions.append(PrefilterDecision(
                candidate=cand, keep=False, reason=REASON_OUTSIDE_LOOKBACK,
            ))
            continue

        # Gate 9: undated handling. N1 change only for Tier 1.
        if not effective_published_at:
            undated_tier = source_tier(source) if source is not None else None
            if undated_tier == "1":
                # N1: keep undated Tier 1, cap-checked per source.
                sid = cand.source_id
                if (
                    undated_tier1_cap_per_source is not None
                    and undated_tier1_cap_per_source >= 1
                    and sid is not None
                    and undated_tier1_kept_by_source.get(sid, 0)
                    >= undated_tier1_cap_per_source
                ):
                    decisions.append(PrefilterDecision(
                        candidate=cand, keep=False,
                        reason=REASON_UNDATED_CAP_EXCEEDED,
                    ))
                    continue
                if sid is not None:
                    undated_tier1_kept_by_source[sid] = (
                        undated_tier1_kept_by_source.get(sid, 0) + 1
                    )
                # Persist as the literal string "unknown". Using replace()
                # keeps this safe whether Candidate is frozen or not.
                if not cand.published_at:
                    cand = replace(cand, published_at="unknown")
                # fall through to kept
            else:
                # Tier 2/3 undated: original behaviour. Drop non-gazette
                # types exactly as today.
                source_type_raw = (
                    read_field(source, "type")
                    if source is not None else None
                )
                source_type = (
                    str(source_type_raw) if source_type_raw else None
                )
                if not _source_is_gazette_type(
                    source_type, gazette_keywords
                ):
                    decisions.append(PrefilterDecision(
                        candidate=cand, keep=False,
                        reason=REASON_UNDATED_NOT_GAZETTE,
                    ))
                    continue
                # gazette-type Tier 2/3 undated falls through to gate 10.

        # Gate 10: headline policy filter, with Tier 1 exemption.
        # (UNCHANGED. Undated Tier 1 we just kept is exempt anyway.)
        tier = source_tier(source) if source is not None else None
        if tier != "1":
            if not _contains_policy_word(cand.title, policy_words):
                decisions.append(PrefilterDecision(
                    candidate=cand, keep=False,
                    reason=REASON_NO_POLICY_WORDS,
                ))
                continue

        seen_canonical.add(canonical)
        decisions.append(PrefilterDecision(
            candidate=cand, keep=True, reason=None,
        ))

    # Gate 11: per-source cap. (UNCHANGED.)
    decisions = _apply_per_source_cap(decisions, per_source_cap)

    return decisions