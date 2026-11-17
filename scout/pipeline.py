"""Pipeline orchestrator for Codex Scout.

Runs the Part 5 stage of the pipeline end to end:
  backlog drain -> discovery (per source + inbox) -> prefilter ->
  persist kept as stage='new' -> fetch and persist kept candidates.

The orchestrator is deliberately thin: it wires the adapters, the prefilter
and fetch.fetch together and writes their outputs to the database. All the
real work lives in those modules.

Per-run caps
------------
- MAX_REQUESTS_PER_RUN  (from .env) caps the number of adapter.discover()
  and fetch.fetch() calls in one run. "Requests" here means fetch-style
  operations, not raw HTTP requests; a single fetch.fetch() call may make
  more than one HTTP request (robots.txt, retries). This is a documented
  approximation. If exact counts are needed, add a Document.requests_made
  field and consume the delta here.
- MAX_COST_USD_PER_RUN  is not consumed by Part 5 (no LLM calls yet). It
  is honoured by the classification stage (Part 6).

Runs are recorded in the runs table with:
  - started_at, finished_at
  - counts_json   (per-source + inbox + totals + budget, JSON)
  - errors        (JSON list of pipeline error strings, or NULL)
  - model_cost_estimate  (0.0 in Part 5)
  - learning_mode_on     (1 when config/validation.yaml says learning mode
                          is on, else 0)

Backlog drain
-------------
Before discovery, any candidates left in stage='new' from a previous run
are fetched and advanced to stage='fetched'/'failed'. This makes a
cap-hit run self-healing: the next run finishes the previous run's queue
before starting new work.

Kept candidates are persisted as stage='new' immediately after the
prefilter, before any HTTP happens. That guarantees they survive a
budget-capped run and are picked up by the next run's backlog drain.
The subsequent fetch step UPDATEs those rows in place; it never inserts
a second row for the same candidate.

Filtered candidates
-------------------
Every prefilter rejection is persisted as stage='filtered' with the reason
in failure_reason, for free (no HTTP, no budget) — EXCEPT "count-only"
rejections. Count-only reasons are those whose URL is either already
represented in the candidates table (duplicate_of_existing, duplicate_in_run)
or is a known-noise drop that would only grow the table without adding
information (url_pattern_skip, undated_not_gazette, over_source_cap). Those
are counted in the run report only. See _COUNT_ONLY_REASONS below.

Untrustworthy dates
-------------------
A source may emit a sitemap or feed where every item carries the same
"today" date. If a single source contributes at least min_candidates
candidates to one batch and at least same_date_pct percent of them share
the same published_at, that source's candidates are treated as undated
for the prefilter's lookback and undated gates. The thresholds live in
config/prefilter.yaml. The stored published_at value on each row is left
as the source reported it. Detection is a pure function on the batch.

Source eligibility
------------------
Sources are skipped (with a reason in the run report, but without consuming
budget) when:
  - they are flagged out_of_scope or marked as duplicates
  - their country is Australia or New Zealand
  - their method has no adapter, or their required field is missing
  - their method is 'manual' (nothing automatic to run)

Health
------
Each source's discovery health (ok / empty / unreachable / error / baseline)
is written back to sources.health, unless the result is 'not_configured' —
that means config, not network, and audit owns that field. Discovery
always refreshes sources.last_checked.

Safety
------
Never imports sqlite3. All DB access is via scout.db.Database.
Every adapter call and every fetch.fetch call is wrapped so an unexpected
exception is recorded in the run's errors list and the run continues.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from scout.config import (
    get_policy_words,
    get_prefilter_config,
    get_settings,
    get_validation,
)
from scout.db import Database
from scout.discovery.base import (
    Candidate,
    is_eligible,
    read_field,
    source_country,
)
from scout.discovery.page_change import PageChangeAdapter
from scout.discovery.rss import RssAdapter
from scout.discovery.sitemap import SitemapAdapter
from scout.discovery.url_inbox import UrlInboxAdapter
from scout.fetch import FetchConfig, HostRateLimiter, fetch
from scout.log import get_logger
from scout.prefilter import (
    REASON_DUPLICATE_IN_RUN,
    REASON_DUPLICATE_OF_EXISTING,
    REASON_OVER_SOURCE_CAP,
    REASON_UNDATED_NOT_GAZETTE,
    REASON_URL_PATTERN_SKIP,
    PrefilterDecision,
    flatten_policy_words,
    prefilter,
)


log = get_logger("pipeline")

# Countries excluded from scope by the brief. Duplicated here as a final
# defence even though each adapter and the prefilter already check.
_EXCLUDED_COUNTRIES = frozenset({"australia", "new zealand"})

# Health values that reflect a real probe outcome and should be written
# back to sources.health. not_configured is a config issue, not a probe.
# "baseline" is a healthy first-run outcome and should refresh the source
# the same way ok/empty do.
_HEALTH_TO_PERSIST = frozenset({
    "ok", "redirected", "empty", "unreachable", "blocked", "slow",
    "error", "baseline",
})

# Map from a count-only prefilter reason to the _Counts attribute that
# tallies it. Count-only reasons are counted in the run report but not
# persisted as candidates rows. Two of them (the duplicates) mean "this URL
# is already represented by an existing row". The other three are known
# noise that would only grow the table.
_REASON_TO_COUNTER: dict[str, str] = {
    REASON_DUPLICATE_OF_EXISTING: "duplicates",
    REASON_DUPLICATE_IN_RUN: "duplicates",
    REASON_URL_PATTERN_SKIP: "url_pattern_skip",
    REASON_UNDATED_NOT_GAZETTE: "undated_not_gazette",
    REASON_OVER_SOURCE_CAP: "over_source_cap",
}

_COUNT_ONLY_REASONS: frozenset[str] = frozenset(_REASON_TO_COUNTER.keys())


# ---------------------------------------------------------------------------
# Run summary
# ---------------------------------------------------------------------------

@dataclass
class RunSummary:
    """Everything the CLI (or Streamlit) needs to display a run."""

    run_id: int
    started_at: str
    finished_at: str
    counts: dict[str, Any]
    errors: list[str]
    learning_mode: bool
    budget_max: int
    budget_used: int
    budget_exhausted_during: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "learning_mode": self.learning_mode,
            "budget": {
                "max": self.budget_max,
                "used": self.budget_used,
                "exhausted_during": self.budget_exhausted_during,
            },
            "counts": self.counts,
            "errors": list(self.errors),
        }

    @property
    def totals(self) -> dict[str, int]:
        return self.counts.get("totals", {})


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

class _Budget:
    """A very simple non-negative counter."""

    def __init__(self, max_units: int) -> None:
        self.max = max(0, int(max_units))
        self.used = 0

    def available(self) -> bool:
        return self.used < self.max

    def consume(self) -> bool:
        if not self.available():
            return False
        self.used += 1
        return True


# ---------------------------------------------------------------------------
# Per-source counters
# ---------------------------------------------------------------------------

@dataclass
class _Counts:
    found: int = 0
    new: int = 0
    filtered: int = 0
    duplicates: int = 0
    url_pattern_skip: int = 0
    undated_not_gazette: int = 0
    over_source_cap: int = 0
    dates_flooded: int = 0
    fetched: int = 0
    failed: int = 0
    health: str | None = None
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "found": self.found,
            "new": self.new,
            "filtered": self.filtered,
            "duplicates": self.duplicates,
            "url_pattern_skip": self.url_pattern_skip,
            "undated_not_gazette": self.undated_not_gazette,
            "over_source_cap": self.over_source_cap,
            "dates_flooded": self.dates_flooded,
            "fetched": self.fetched,
            "failed": self.failed,
        }
        if self.health is not None:
            d["health"] = self.health
        if self.skip_reason is not None:
            d["skip_reason"] = self.skip_reason
        return d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _classify_source_for_discovery(
    source: Mapping[str, Any],
) -> tuple[bool, str | None]:
    """Return (should_run, skip_reason). Reasons are plain English."""
    if not is_eligible(source):
        return (False, "out_of_scope or duplicate")
    country = (source_country(source) or "").lower()
    if country in _EXCLUDED_COUNTRIES:
        return (False, f"country in scope exclusion list: {country}")
    method = read_field(source, "method")
    if method == "rss":
        if not read_field(source, "feed_url"):
            return (False, "no feed_url configured")
        return (True, None)
    if method == "sitemap":
        if not read_field(source, "sitemap_url"):
            return (False, "no sitemap_url configured")
        return (True, None)
    if method == "page_change":
        if not read_field(source, "url"):
            return (False, "no url configured")
        return (True, None)
    return (False, f"unsupported method: {method!r}")


def _adapter_for(
    method: str | None,
    rss: RssAdapter,
    sitemap: SitemapAdapter,
    page_change: PageChangeAdapter,
):
    if method == "rss":
        return rss
    if method == "sitemap":
        return sitemap
    if method == "page_change":
        return page_change
    return None


def _detect_untrustworthy_date_sources(
    all_candidates: list[Candidate],
    prefilter_config: Mapping[str, Any],
) -> dict[int, int]:
    """Return {source_id: max_same_date_count} for flooding sources.

    A source qualifies when:
      - it contributes at least min_candidates candidates to this batch, AND
      - at least same_date_pct percent of those candidates share the same
        non-None published_at date.

    Pure function: no DB, no HTTP, no side effects. The returned value maps
    each qualifying source to the count of candidates on its most common
    date (which is the number reported as dates_flooded for that source).
    """
    cfg = prefilter_config.get("untrustworthy_date") or {}
    min_candidates = int(cfg.get("min_candidates", 20))
    same_date_pct = int(cfg.get("same_date_pct", 90))
    if min_candidates < 1 or same_date_pct < 0:
        return {}

    total_by_sid: dict[int, int] = {}
    dates_by_sid: dict[int, dict[str, int]] = {}
    for cand in all_candidates:
        sid = cand.source_id
        if sid is None:
            continue
        total_by_sid[sid] = total_by_sid.get(sid, 0) + 1
        if cand.published_at:
            bucket = dates_by_sid.setdefault(sid, {})
            bucket[cand.published_at] = bucket.get(cand.published_at, 0) + 1

    result: dict[int, int] = {}
    for sid, total in total_by_sid.items():
        if total < min_candidates:
            continue
        bucket = dates_by_sid.get(sid, {})
        if not bucket:
            continue
        max_same = max(bucket.values())
        pct = (max_same * 100) / total
        if pct >= same_date_pct:
            result[sid] = max_same
    return result


def _drain_backlog(
    database: Database,
    rate_limiter: HostRateLimiter,
    fetch_config: FetchConfig,
    budget: _Budget,
    per_source: dict[int, _Counts],
) -> str | None:
    """Fetch any candidates left in stage='new' from a previous run.

    Returns "backlog" when the budget was exhausted here, else None.
    """
    backlog = database.query(
        "SELECT candidate_id, url, source_id FROM candidates "
        "WHERE stage = 'new' ORDER BY candidate_id ASC"
    )
    if not backlog:
        return None
    log.info("Backlog: %d candidate(s) from previous run", len(backlog))
    for row in backlog:
        if not budget.consume():
            return "backlog"
        try:
            doc = fetch(
                row["url"],
                rate_limiter,
                candidate_id=row["candidate_id"],
                config=fetch_config,
                extract_text=True,
            )
        except Exception as exc:  # defensive; fetch.fetch should not raise
            log.exception("Backlog fetch raised for %s", row["url"])
            database.update(
                "candidates",
                {"candidate_id": row["candidate_id"]},
                {
                    "stage": "failed",
                    "failure_reason": f"pipeline error: {exc!r}",
                    "fetched_at": _utcnow(),
                },
            )
            continue
        database.update(
            "candidates",
            {"candidate_id": row["candidate_id"]},
            doc.to_candidate_update(_utcnow()),
        )
        sid = row["source_id"]
        if sid is not None:
            counts = per_source.setdefault(sid, _Counts())
            if doc.status == "fetched":
                counts.fetched += 1
            else:
                counts.failed += 1
    return None


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def run_scout(
    *,
    database: Database | None = None,
    inbox_path: Path | str | None = None,
    state_dir: Path | str | None = None,
    today: date | None = None,
) -> RunSummary:
    """Run one discovery pass. Never raises for network problems."""
    own_db = database is None
    if own_db:
        database = Database()
    try:
        return _run(database, inbox_path, state_dir, today)
    finally:
        if own_db:
            database.close()


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _run(
    database: Database,
    inbox_path: Path | str | None,
    state_dir: Path | str | None,
    today: date | None,
) -> RunSummary:
    started_at = _utcnow()
    settings = get_settings()
    validation = get_validation()
    prefilter_config = get_prefilter_config()
    policy_words = flatten_policy_words(get_policy_words())
    learning_mode = bool(validation.get("learning_mode", True))

    budget = _Budget(settings.get("max_requests_per_run", 500))
    if budget.max <= 0:
        log.warning(
            "MAX_REQUESTS_PER_RUN is %d; nothing will run this cycle.", budget.max
        )

    rate_limiter = HostRateLimiter(min_interval=1.0)
    fetch_config = FetchConfig.from_settings(settings)
    lookback_days = int(settings.get("lookback_days", 14))

    rss = RssAdapter()
    sitemap = SitemapAdapter()
    page_change = PageChangeAdapter(state_dir=state_dir)
    inbox = UrlInboxAdapter(inbox_path=inbox_path)

    run_id = database.insert(
        "runs",
        {
            "started_at": started_at,
            "learning_mode_on": 1 if learning_mode else 0,
        },
    )

    errors: list[str] = []
    per_source: dict[int, _Counts] = {}
    inbox_counts = _Counts()
    budget_exhausted_during: str | None = None

    # 1. Backlog drain.
    budget_exhausted_during = _drain_backlog(
        database, rate_limiter, fetch_config, budget, per_source
    )
    if budget_exhausted_during is not None:
        log.warning("Budget exhausted during backlog drain")
        return _finalize(
            database, run_id, started_at, per_source, inbox_counts,
            budget, budget_exhausted_during, errors, learning_mode,
        )

    # 2. Load sources.
    source_rows = database.query(
        "SELECT * FROM sources ORDER BY source_id ASC"
    )
    sources_by_id: dict[int, dict[str, Any]] = {
        r["source_id"]: dict(r) for r in source_rows
    }

    # 3. Discovery per source.
    all_candidates: list[Candidate] = []
    for sid, source in sources_by_id.items():
        counts = per_source.setdefault(sid, _Counts())
        should_run, skip_reason = _classify_source_for_discovery(source)
        if not should_run:
            counts.skip_reason = skip_reason
            continue

        method = read_field(source, "method")
        adapter = _adapter_for(method, rss, sitemap, page_change)
        if adapter is None:
            counts.skip_reason = f"no adapter for method: {method!r}"
            continue

        if not budget.consume():
            budget_exhausted_during = "discovery"
            log.warning(
                "Budget exhausted before source %d (%s)", sid, source.get("name")
            )
            break

        try:
            result = adapter.discover(source, rate_limiter=rate_limiter)
        except Exception as exc:
            log.exception("Adapter raised for source %d", sid)
            errors.append(f"source {sid}: {exc!r}")
            counts.health = "error"
            continue

        counts.health = result.health
        counts.found = len(result.candidates)
        all_candidates.extend(result.candidates)

        if result.health in _HEALTH_TO_PERSIST:
            database.update(
                "sources",
                {"source_id": sid},
                {"health": result.health, "last_checked": _utcnow()},
            )

    # 4. Inbox discovery.
    if budget_exhausted_during is None:
        if budget.consume():
            try:
                inbox_result = inbox.discover(rate_limiter=rate_limiter)
                inbox_counts.health = inbox_result.health
                inbox_counts.found = len(inbox_result.candidates)
                all_candidates.extend(inbox_result.candidates)
            except Exception as exc:
                log.exception("Inbox adapter raised")
                errors.append(f"inbox: {exc!r}")
                inbox_counts.health = "error"
        else:
            budget_exhausted_during = "discovery"
            log.warning("Budget exhausted before inbox")

    # 5a. Detect untrustworthy-date sources for this batch (pure, free).
    flood_info = _detect_untrustworthy_date_sources(
        all_candidates, prefilter_config
    )
    untrustworthy_sources = set(flood_info.keys())
    for sid, count in flood_info.items():
        if sid in per_source:
            per_source[sid].dates_flooded = count
    if untrustworthy_sources:
        log.info(
            "Untrustworthy-date sources this run: %s",
            sorted(untrustworthy_sources),
        )

    # 5b. Prefilter.
    existing = {
        row["canonical_url"]
        for row in database.query(
            "SELECT DISTINCT canonical_url FROM candidates "
            "WHERE canonical_url IS NOT NULL"
        )
    }
    decisions = prefilter(
        all_candidates,
        existing_canonical_urls=existing,
        sources_by_id=sources_by_id,
        policy_words=policy_words,
        lookback_days=lookback_days,
        today=today,
        untrustworthy_sources=untrustworthy_sources,
        gazette_type_keywords=tuple(
            prefilter_config.get("gazette_type_keywords", ())
        ),
        per_source_cap=int(prefilter_config.get("per_source_cap", 50)),
        url_skip_patterns=tuple(
            prefilter_config.get("url_skip_patterns", ())
        ),
    )

    # 6. Persist filtered candidates (free) and persist kept ones as
    #    stage='new' (also free — no HTTP, no budget). Persisting kept
    #    candidates BEFORE step 7 guarantees they survive a budget-capped
    #    run and are picked up by the next run's backlog drain.
    #
    #    Count-only rejections are counted in the run report but NOT
    #    persisted. See _REASON_TO_COUNTER for the mapping.
    kept_persisted: list[tuple[PrefilterDecision, int]] = []
    for decision in decisions:
        if not decision.keep:
            reason = decision.reason or ""
            counter_attr = _REASON_TO_COUNTER.get(reason)
            if counter_attr is not None:
                _tally_count_only(
                    decision, per_source, inbox_counts, counter_attr
                )
            else:
                _persist_filtered(database, decision, errors)
                _tally_filtered(decision, per_source, inbox_counts)
        else:
            cid = _persist_new(database, decision, errors)
            if cid is not None:
                _tally_new(decision, per_source, inbox_counts)
                kept_persisted.append((decision, cid))

    # 7. Fetch kept candidates (budget-limited). Each candidate already has
    #    a stage='new' row; this step UPDATEs that row, never inserts.
    if budget_exhausted_during is None:
        for decision, cid in kept_persisted:
            if not budget.consume():
                budget_exhausted_during = "fetch"
                log.warning(
                    "Budget exhausted during fetch; %d candidate(s) not fetched",
                    len(kept_persisted) - _count_processed(
                        kept_persisted, per_source, inbox_counts
                    ),
                )
                break
            _fetch_and_persist(
                database, decision, cid, rate_limiter, fetch_config,
                per_source, inbox_counts, errors,
            )

    return _finalize(
        database, run_id, started_at, per_source, inbox_counts,
        budget, budget_exhausted_during, errors, learning_mode,
    )


def _persist_filtered(
    database: Database,
    decision: PrefilterDecision,
    errors: list[str],
) -> None:
    cand = decision.candidate
    try:
        database.insert(
            "candidates",
            {
                "source_id": cand.source_id,
                "url": cand.url,
                "canonical_url": cand.canonical_url,
                "title": cand.title,
                "published_at": cand.published_at,
                "discovered_via": cand.discovered_via,
                "stage": "filtered",
                "failure_reason": decision.reason,
            },
        )
    except Exception as exc:
        log.exception("Could not insert filtered candidate %s", cand.url)
        errors.append(f"insert filtered {cand.url!r}: {exc!r}")


def _persist_new(
    database: Database,
    decision: PrefilterDecision,
    errors: list[str],
) -> int | None:
    """Insert a kept candidate as stage='new'. Return candidate_id or None."""
    cand = decision.candidate
    try:
        return database.insert(
            "candidates",
            {
                "source_id": cand.source_id,
                "url": cand.url,
                "canonical_url": cand.canonical_url,
                "title": cand.title,
                "published_at": cand.published_at,
                "discovered_via": cand.discovered_via,
                "stage": "new",
            },
        )
    except Exception as exc:
        log.exception("Could not insert kept candidate %s", cand.url)
        errors.append(f"insert kept {cand.url!r}: {exc!r}")
        return None


def _tally_filtered(
    decision: PrefilterDecision,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
) -> None:
    cand = decision.candidate
    if cand.source_id is not None and cand.source_id in per_source:
        per_source[cand.source_id].filtered += 1
    else:
        inbox_counts.filtered += 1


def _tally_count_only(
    decision: PrefilterDecision,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
    attr: str,
) -> None:
    """Increment the given _Counts attribute on the right target."""
    cand = decision.candidate
    target = (
        per_source.get(cand.source_id)
        if cand.source_id is not None and cand.source_id in per_source
        else None
    )
    if target is None:
        target = inbox_counts
    setattr(target, attr, getattr(target, attr) + 1)


def _tally_new(
    decision: PrefilterDecision,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
) -> None:
    cand = decision.candidate
    if cand.source_id is not None and cand.source_id in per_source:
        per_source[cand.source_id].new += 1
    else:
        inbox_counts.new += 1


def _fetch_and_persist(
    database: Database,
    decision: PrefilterDecision,
    candidate_id: int,
    rate_limiter: HostRateLimiter,
    fetch_config: FetchConfig,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
    errors: list[str],
) -> None:
    cand = decision.candidate
    now = _utcnow()

    try:
        doc = fetch(
            cand.url,
            rate_limiter,
            candidate_id=candidate_id,
            config=fetch_config,
            extract_text=True,
        )
    except Exception as exc:  # fetch.fetch should not raise, but be safe
        log.exception("fetch.fetch raised for %s", cand.url)
        errors.append(f"fetch {cand.url!r}: {exc!r}")
        database.update(
            "candidates",
            {"candidate_id": candidate_id},
            {
                "stage": "failed",
                "failure_reason": f"pipeline error: {exc!r}",
                "fetched_at": now,
            },
        )
        _tally_fetch(cand, per_source, inbox_counts, success=False)
        return

    database.update(
        "candidates", {"candidate_id": candidate_id},
        doc.to_candidate_update(now),
    )
    _tally_fetch(
        cand, per_source, inbox_counts, success=(doc.status == "fetched")
    )


def _tally_fetch(
    cand: Candidate,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
    success: bool,
) -> None:
    target = (
        per_source.get(cand.source_id)
        if cand.source_id is not None
        else None
    )
    if target is None:
        target = inbox_counts
    if success:
        target.fetched += 1
    else:
        target.failed += 1


def _count_processed(
    kept_persisted: list[tuple[PrefilterDecision, int]],
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
) -> int:
    total = 0
    for counts in per_source.values():
        total += counts.fetched + counts.failed
    total += inbox_counts.fetched + inbox_counts.failed
    return total


def _finalize(
    database: Database,
    run_id: int,
    started_at: str,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
    budget: _Budget,
    budget_exhausted_during: str | None,
    errors: list[str],
    learning_mode: bool,
) -> RunSummary:
    finished_at = _utcnow()

    totals = {
        "found": 0,
        "new": 0,
        "filtered": 0,
        "duplicates": 0,
        "url_pattern_skip": 0,
        "undated_not_gazette": 0,
        "over_source_cap": 0,
        "dates_flooded": 0,
        "fetched": 0,
        "failed": 0,
    }
    per_source_json: dict[str, dict[str, Any]] = {}
    for sid, counts in per_source.items():
        per_source_json[str(sid)] = counts.to_dict()
        for k in totals:
            totals[k] += getattr(counts, k)
    inbox_dict = inbox_counts.to_dict()
    for k in totals:
        totals[k] += getattr(inbox_counts, k)

    sources_processed = sum(1 for c in per_source.values() if c.health is not None)
    sources_skipped = sum(
        1 for c in per_source.values() if c.skip_reason is not None
    )

    counts_json: dict[str, Any] = {
        "sources_processed": sources_processed,
        "sources_skipped": sources_skipped,
        "per_source": per_source_json,
        "inbox": inbox_dict,
        "totals": totals,
        "budget": {
            "max": budget.max,
            "used": budget.used,
            "exhausted_during": budget_exhausted_during,
        },
    }

    database.update(
        "runs",
        {"run_id": run_id},
        {
            "finished_at": finished_at,
            "counts_json": json.dumps(counts_json, ensure_ascii=False),
            "errors": json.dumps(errors) if errors else None,
            "model_cost_estimate": 0.0,
        },
    )

    log.info(
        "Run %d finished: found=%d new=%d filtered=%d duplicates=%d "
        "url_skip=%d undated_drop=%d over_cap=%d dates_flooded=%d "
        "fetched=%d failed=%d (budget %d/%d%s)",
        run_id,
        totals["found"],
        totals["new"],
        totals["filtered"],
        totals["duplicates"],
        totals["url_pattern_skip"],
        totals["undated_not_gazette"],
        totals["over_source_cap"],
        totals["dates_flooded"],
        totals["fetched"],
        totals["failed"],
        budget.used,
        budget.max,
        f", exhausted during {budget_exhausted_during}"
        if budget_exhausted_during
        else "",
    )

    return RunSummary(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        counts=counts_json,
        errors=errors,
        learning_mode=learning_mode,
        budget_max=budget.max,
        budget_used=budget.used,
        budget_exhausted_during=budget_exhausted_during,
    )