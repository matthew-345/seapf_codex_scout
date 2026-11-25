"""Pipeline orchestrator for Codex Scout.

Runs the Part 5 stage of the pipeline end to end:
  discovery (per-country, fair-share) -> prefilter ->
  persist kept as stage='new' -> fetch kept -> backlog drain.

Budget order (T2): discovery gets first claim on max_requests_per_run,
fair-shared across every unfinished country. Fetch consumes what is left.
The backlog drain runs LAST and only consumes leftover budget. Every run
touches every unfinished country at least once.

See scout/db.py (T1) for sweep_* tables. Never edits db.py.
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
    REASON_UNDATED_CAP_EXCEEDED,  # N1
    REASON_UNDATED_NOT_GAZETTE,
    REASON_URL_PATTERN_SKIP,
    PrefilterDecision,
    flatten_policy_words,
    prefilter,
)


log = get_logger("pipeline")

_EXCLUDED_COUNTRIES = frozenset({"australia", "new zealand"})
_AUTOMATED_METHODS = ("rss", "sitemap", "page_change")
_UNMAPPED_SENTINEL = "(unmapped)"

_HEALTH_TO_PERSIST = frozenset({
    "ok", "redirected", "empty", "unreachable", "blocked", "slow",
    "error", "baseline",
})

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
    sweep: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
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
        if self.sweep is not None:
            d["sweep"] = self.sweep
        return d

    @property
    def totals(self) -> dict[str, int]:
        return self.counts.get("totals", {})


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

class _Budget:
    """Non-negative counter.

    `consume(force=True)` is used for the guarantee that every country starts
    at least one source even when the budget is exhausted. It always returns
    True, but only increments `used` when there is room — so budget.used never
    exceeds budget.max, which keeps the existing reporting invariant.
    """

    def __init__(self, max_units: int) -> None:
        self.max = max(0, int(max_units))
        self.used = 0

    def available(self) -> bool:
        return self.used < self.max

    def consume(self, force: bool = False) -> bool:
        if not force and not self.available():
            return False
        if self.available():
            self.used += 1
        return True


def _compute_country_allowance(
    remaining_budget: int,
    countries_not_started: int,
    min_units_per_country: int,
) -> int:
    """Allowance for one country. Extracted so T3 can call it twice."""
    if countries_not_started <= 0:
        return max(0, remaining_budget)
    return max(
        int(min_units_per_country),
        max(0, remaining_budget) // countries_not_started,
    )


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
    undated_cap_exceeded: int = 0
    over_source_cap: int = 0
    dates_flooded: int = 0
    kept_undated: int = 0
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
            "undated_cap_exceeded": self.undated_cap_exceeded,
            "over_source_cap": self.over_source_cap,
            "dates_flooded": self.dates_flooded,
            "kept_undated": self.kept_undated,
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


def _get_country_key(source: Mapping[str, Any]) -> str:
    c = source.get("country")
    return c if c else _UNMAPPED_SENTINEL


def _classify_source_for_discovery(
    source: Mapping[str, Any],
) -> tuple[bool, str | None]:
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


def _sources_in_country(
    sources_by_id: Mapping[int, Mapping[str, Any]],
    country_key: str,
    automated_only: bool = False,
) -> list[Mapping[str, Any]]:
    out: list[Mapping[str, Any]] = []
    for s in sources_by_id.values():
        if _get_country_key(s) != country_key:
            continue
        if automated_only and s.get("method") not in _AUTOMATED_METHODS:
            continue
        out.append(s)
    return out


def _order_unfinished_countries(
    unfinished: list[str],
    sources_by_id: Mapping[int, Mapping[str, Any]],
) -> list[str]:
    """Order by oldest last_checked among automated sources; NULL first; ties
    by country name. Countries with no automated sources sort as NULL."""
    def key(country: str):
        automated = _sources_in_country(
            sources_by_id, country, automated_only=True
        )
        if not automated:
            return (0, "", country)
        lcs = [s.get("last_checked") for s in automated]
        if any(lc is None for lc in lcs):
            return (0, "", country)
        return (1, min(lcs), country)
    return sorted(unfinished, key=key)


def _order_country_sources(
    automated_sources: list[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    def key(s: Mapping[str, Any]):
        lc = s.get("last_checked")
        sid = s.get("source_id", 0)
        if lc is None:
            return (0, 0, sid)
        return (1, lc, sid)
    return sorted(automated_sources, key=key)


def _read_sweep_progress(
    database: Database, sweep_id: int
) -> dict[str, dict[str, Any]]:
    rows = database.query(
        "SELECT country, status, counts_json FROM sweep_coverage "
        "WHERE sweep_id = ? ORDER BY id",
        [sweep_id],
    )
    result: dict[str, dict[str, Any]] = {}
    for r in rows:
        progress: dict[str, Any] = {}
        if r["counts_json"]:
            try:
                progress = json.loads(r["counts_json"])
                if not isinstance(progress, dict):
                    progress = {}
            except (ValueError, TypeError):
                progress = {}
        progress["_status"] = r["status"]
        result[r["country"]] = progress
    return result


def _detect_untrustworthy_date_sources(
    all_candidates: list[Candidate],
    prefilter_config: Mapping[str, Any],
) -> dict[int, int]:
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
        except Exception as exc:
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
# Per-country discovery
# ---------------------------------------------------------------------------

def _process_country(
    *,
    database: Database,
    sweep_id: int,
    country: str,
    sources_by_id: Mapping[int, Mapping[str, Any]],
    budget: _Budget,
    min_units: int,
    remaining_budget: int,
    countries_not_started: int,
    prior_progress: Mapping[str, Any],
    rss: RssAdapter,
    sitemap: SitemapAdapter,
    page_change: PageChangeAdapter,
    rate_limiter: HostRateLimiter,
    errors: list[str],
    all_candidates: list[Candidate],
    per_source: dict[int, _Counts],
) -> dict[str, Any]:
    """Run discovery for one country. Returns a small dict for the report."""
    automated = _sources_in_country(
        sources_by_id, country, automated_only=True
    )

    if not automated:
        counts_payload = {"automated_sources": 0, "manual_only": True}
        database.mark_country_done(sweep_id, country, counts_payload)
        return {
            "country": country,
            "status": "manual only",
            "sources_total": 0,
            "sources_attempted": 0,
            "units_spent": 0,
            "errors": 0,
            "candidates_new": 0,
            "manual_only": True,
        }

    ordered = _order_country_sources(automated)
    source_ids_done: list[int] = list(prior_progress.get("source_ids_done", []))
    done_set = set(source_ids_done)

    country_spent = 0
    country_errors = int(prior_progress.get("errors", 0) or 0)
    country_candidates_new = int(prior_progress.get("candidates_new", 0) or 0)
    prior_units = int(prior_progress.get("units_spent", 0) or 0)

    allowance = _compute_country_allowance(
        remaining_budget, countries_not_started, min_units
    )

    for source in ordered:
        sid = source.get("source_id")
        if sid in done_set:
            continue
        if country_spent >= allowance:
            break

        counts = per_source.setdefault(sid, _Counts())

        should_run, skip_reason = _classify_source_for_discovery(source)
        if not should_run:
            counts.skip_reason = skip_reason
            source_ids_done.append(sid)
            done_set.add(sid)
            continue

        method = read_field(source, "method")
        adapter = _adapter_for(method, rss, sitemap, page_change)
        if adapter is None:
            counts.skip_reason = f"no adapter for method: {method!r}"
            source_ids_done.append(sid)
            done_set.add(sid)
            continue

        is_first = country_spent == 0
        if not budget.available():
            if not is_first:
                break
            budget.consume(force=True)
        else:
            budget.consume()
        country_spent += 1

        try:
            result = adapter.discover(source, rate_limiter=rate_limiter)
        except Exception as exc:
            log.exception("Adapter raised for source %s", sid)
            errors.append(f"source {sid}: {exc!r}")
            counts.health = "error"
            country_errors += 1
            source_ids_done.append(sid)
            done_set.add(sid)
            continue

        counts.health = result.health
        counts.found = len(result.candidates)
        all_candidates.extend(result.candidates)
        source_ids_done.append(sid)
        done_set.add(sid)
        country_candidates_new += len(result.candidates)

        if result.health in _HEALTH_TO_PERSIST:
            database.update(
                "sources",
                {"source_id": sid},
                {"health": result.health, "last_checked": _utcnow()},
            )

    sources_total = len(automated)
    sources_attempted = len(source_ids_done)

    progress: dict[str, Any] = {
        "sources_total": sources_total,
        "sources_attempted": sources_attempted,
        "source_ids_done": source_ids_done,
        "units_spent": prior_units + country_spent,
        "errors": country_errors,
        "candidates_new": country_candidates_new,
    }

    if sources_attempted >= sources_total:
        database.mark_country_done(sweep_id, country, progress)
        status = "done"
    else:
        database.mark_country_pending(sweep_id, country)
        database.update(
            "sweep_coverage",
            {"sweep_id": sweep_id, "country": country},
            {"counts_json": json.dumps(progress)},
        )
        status = "pending"

    return {
        "country": country,
        "status": status,
        "sources_total": sources_total,
        "sources_attempted": sources_attempted,
        "units_spent": progress["units_spent"],
        "errors": country_errors,
        "candidates_new": country_candidates_new,
        "manual_only": False,
    }


def _build_sweep_summary(
    database: Database, sweep_id: int, budget: _Budget, closed: bool = False,
    ordered_countries: list[str] | None = None,
) -> dict[str, Any]:
    rows = database.query(
        "SELECT country, status, counts_json FROM sweep_coverage "
        "WHERE sweep_id = ? ORDER BY id",
        [sweep_id],
    )
    by_country: dict[str, dict[str, Any]] = {}
    for r in rows:
        counts: dict[str, Any] = {}
        if r["counts_json"]:
            try:
                counts = json.loads(r["counts_json"]) or {}
            except (ValueError, TypeError):
                counts = {}
        raw_status = r["status"]
        display_status = raw_status
        if raw_status == "done" and counts.get("manual_only"):
            display_status = "manual only"
        by_country[r["country"]] = {
            "country": r["country"],
            "status": display_status,
            "raw_status": raw_status,
            "sources_total": int(counts.get("sources_total", 0) or 0),
            "sources_attempted": int(counts.get("sources_attempted", 0) or 0),
            "units_spent": int(counts.get("units_spent", 0) or 0),
            "manual_only": bool(counts.get("manual_only", False)),
        }

    if ordered_countries is not None:
        seen = set(ordered_countries)
        order = list(ordered_countries) + [
            c for c in by_country if c not in seen
        ]
    else:
        order = [r["country"] for r in rows]

    countries = [by_country[c] for c in order if c in by_country]
    done = sum(1 for c in countries if c["raw_status"] == "done")
    total = len(countries)
    complete = bool(closed) or (total > 0 and done >= total)
    unfinished_names = [c["country"] for c in countries if c["raw_status"] != "done"]

    return {
        "sweep_id": sweep_id,
        "lane": "registry",
        "complete": complete,
        "countries_done": done,
        "countries_total": total,
        "budget_max": budget.max,
        "budget_used": budget.used,
        "countries": countries,
        "unfinished": unfinished_names,
    }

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
    own_db = database is None
    if own_db:
        database = Database()
    try:
        return _run(database, inbox_path, state_dir, today)
    finally:
        if own_db:
            database.close()


def plan_sweep(database: Database | None = None) -> dict[str, Any]:
    """Return the sweep plan without writing anything or making network calls."""
    own_db = database is None
    if own_db:
        database = Database()
    try:
        settings = get_settings()
        budget_max = int(settings.get("max_requests_per_run", 500))
        min_units = int(settings.get("min_units_per_country", 3))

        rows = database.query("SELECT * FROM sources ORDER BY source_id ASC")
        sources_by_id = {r["source_id"]: dict(r) for r in rows}
        all_countries = sorted({_get_country_key(s) for s in sources_by_id.values()})

        sweep_row = database.query(
            "SELECT sweep_id FROM sweeps WHERE lane = 'registry' "
            "ORDER BY sweep_id DESC LIMIT 1"
        )
        if sweep_row:
            sweep_id = sweep_row[0]["sweep_id"]
            unfinished = database.list_unfinished_countries(sweep_id)
            if not unfinished:
                sweep_id = None
                unfinished = list(all_countries)
                has_open = False
            else:
                has_open = True
        else:
            sweep_id = None
            unfinished = list(all_countries)
            has_open = False

        ordered = _order_unfinished_countries(unfinished, sources_by_id)

        remaining = budget_max
        countries: list[dict[str, Any]] = []
        for i, country in enumerate(ordered):
            not_started = len(ordered) - i
            allowance = _compute_country_allowance(remaining, not_started, min_units)
            automated = len(_sources_in_country(sources_by_id, country, automated_only=True))
            total = len(_sources_in_country(sources_by_id, country, automated_only=False))
            countries.append({
                "country": country,
                "allowance": allowance,
                "automated_sources": automated,
                "total_sources": total,
            })
            remaining = max(0, remaining - allowance)

        return {
            "sweep_id": sweep_id,
            "has_open_sweep": has_open,
            "budget_max": budget_max,
            "min_units_per_country": min_units,
            "countries": countries,
        }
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
    _lm = validation.get("learning_mode", True)
    learning_mode = bool(_lm.get("enabled", True)) if isinstance(_lm, dict) else bool(_lm)

    budget = _Budget(settings.get("max_requests_per_run", 500))
    min_units = int(settings.get("min_units_per_country", 3))
    if budget.max <= 0:
        log.warning(
            "MAX_REQUESTS_PER_RUN is %d; discovery will still start each "
            "country once and leave the sweep open.", budget.max,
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

    # Load sources.
    source_rows = database.query("SELECT * FROM sources ORDER BY source_id ASC")
    sources_by_id: dict[int, dict[str, Any]] = {
        r["source_id"]: dict(r) for r in source_rows
    }

    # Pre-mark non-automated sources as skipped so sources_skipped tallies them.
    for sid, src in sources_by_id.items():
        if src.get("method") not in _AUTOMATED_METHODS:
            c = per_source.setdefault(sid, _Counts())
            c.skip_reason = f"unsupported method: {src.get('method')!r}"

    all_countries = sorted({_get_country_key(s) for s in sources_by_id.values()})

    # Sweep lifecycle.
    sweep_id = database.get_or_create_open_sweep("registry", all_countries)
    unfinished = database.list_unfinished_countries(sweep_id)
    prior_progress = _read_sweep_progress(database, sweep_id)

    # Country order (snapshot for the report so it reflects the plan).
    ordered = _order_unfinished_countries(unfinished, sources_by_id)
    ordered_for_report = list(ordered)

    # ---- 1. Per-country discovery (fair-share budget). ------------------
    all_candidates: list[Candidate] = []
    for i, country in enumerate(ordered):
        remaining = max(0, budget.max - budget.used)
        not_started = len(ordered) - i
        try:
            _process_country(
                database=database,
                sweep_id=sweep_id,
                country=country,
                sources_by_id=sources_by_id,
                budget=budget,
                min_units=min_units,
                remaining_budget=remaining,
                countries_not_started=not_started,
                prior_progress=prior_progress.get(country, {}),
                rss=rss,
                sitemap=sitemap,
                page_change=page_change,
                rate_limiter=rate_limiter,
                errors=errors,
                all_candidates=all_candidates,
                per_source=per_source,
            )
        except Exception as exc:
            log.exception("Country processing raised for %r", country)
            errors.append(f"country {country!r}: {exc!r}")
            try:
                database.mark_country_error(sweep_id, country, repr(exc))
            except Exception:
                log.exception("mark_country_error failed for %r", country)

    if not budget.available():
        budget_exhausted_during = "discovery"
        log.warning("Budget exhausted during discovery")

    # ---- 2. Backlog drain (BEFORE inbox; leftover budget only). ---------
    if budget_exhausted_during is None:
        drain_result = _drain_backlog(
            database, rate_limiter, fetch_config, budget, per_source
        )
        if drain_result is not None:
            budget_exhausted_during = drain_result

    # ---- 3. Inbox discovery (leftover budget). --------------------------
    if budget_exhausted_during is None:
        if not budget.consume():
            budget_exhausted_during = "discovery"
            log.warning("Budget exhausted before inbox")
        else:
            try:
                inbox_result = inbox.discover(rate_limiter=rate_limiter)
                inbox_counts.health = inbox_result.health
                inbox_counts.found = len(inbox_result.candidates)
                all_candidates.extend(inbox_result.candidates)
            except Exception as exc:
                log.exception("Inbox adapter raised")
                errors.append(f"inbox: {exc!r}")
                inbox_counts.health = "error"

    # ---- 4. Detect undated floods (pure). -------------------------------
    flood_info = _detect_untrustworthy_date_sources(
        all_candidates, prefilter_config
    )
    untrustworthy_sources = set(flood_info.keys())
    for sid, count in flood_info.items():
        if sid in per_source:
            per_source[sid].dates_flooded = count

    # ---- 5. Prefilter. --------------------------------------------------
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
        undated_tier1_cap_per_source=settings.get(
             "undated_tier1_cap_per_source", 40
        ),
    )


    # ---- 6. Persist filtered + new (free). ------------------------------
    kept_persisted: list[tuple[PrefilterDecision, int]] = []
    for decision in decisions:
        if not decision.keep:
            reason = decision.reason or ""
            counter_attr = _REASON_TO_COUNTER.get(reason)
            if counter_attr is not None:
                _tally_count_only(decision, per_source, inbox_counts, counter_attr)
            else:
                _persist_filtered(database, decision, errors)
                _tally_filtered(decision, per_source, inbox_counts)
                # N1: undated_cap_exceeded persists a filtered row (via
                # _persist_filtered above) AND increments its own counter.
                if reason == REASON_UNDATED_CAP_EXCEEDED:
                    _tally_count_only(
                        decision, per_source, inbox_counts,
                        "undated_cap_exceeded",
                    )
        else:
            cid = _persist_new(database, decision, errors)
            if cid is not None:
                _tally_new(decision, per_source, inbox_counts)
                # N1: count kept items with no real date.
                if decision.candidate.published_at in (None, "", "unknown"):
                    _tally_count_only(
                        decision, per_source, inbox_counts, "kept_undated",
                    )
                kept_persisted.append((decision, cid))

    # ---- 7. Fetch kept candidates (leftover budget). --------------------
    if budget_exhausted_during is None:
        for decision, cid in kept_persisted:
            if not budget.consume():
                budget_exhausted_during = "fetch"
                log.warning(
                    "Budget exhausted during fetch; %d candidate(s) left for "
                    "backlog drain", len(kept_persisted),
                )
                break
            _fetch_and_persist(
                database, decision, cid, rate_limiter, fetch_config,
                per_source, inbox_counts, errors,
            )

    # ---- 8. Close sweep if every country is done. ----------------------
    sweep_closed = False
    try:
        sweep_closed = bool(database.try_close_sweep(sweep_id))
    except Exception as exc:
        log.exception("try_close_sweep failed for sweep %d", sweep_id)
        errors.append(f"try_close_sweep: {exc!r}")

    sweep_summary = _build_sweep_summary(
        database, sweep_id, budget, sweep_closed, ordered_for_report
    )

    return _finalize(
        database, run_id, started_at, per_source, inbox_counts,
        budget, budget_exhausted_during, errors, learning_mode,
        sweep=sweep_summary,
    )

def _persist_filtered(
    database: Database, decision: PrefilterDecision, errors: list[str],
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
    database: Database, decision: PrefilterDecision, errors: list[str],
) -> int | None:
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
            cand.url, rate_limiter, candidate_id=candidate_id,
            config=fetch_config, extract_text=True,
        )
    except Exception as exc:
        log.exception("fetch.fetch raised for %s", cand.url)
        errors.append(f"fetch {cand.url!r}: {exc!r}")
        database.update(
            "candidates", {"candidate_id": candidate_id},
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
    _tally_fetch(cand, per_source, inbox_counts, success=(doc.status == "fetched"))


def _tally_fetch(
    cand: Candidate,
    per_source: dict[int, _Counts],
    inbox_counts: _Counts,
    success: bool,
) -> None:
    target = (
        per_source.get(cand.source_id)
        if cand.source_id is not None else None
    )
    if target is None:
        target = inbox_counts
    if success:
        target.fetched += 1
    else:
        target.failed += 1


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
    sweep: dict[str, Any] | None = None,
) -> RunSummary:
    finished_at = _utcnow()

    totals = {
        "found": 0, "new": 0, "filtered": 0, "duplicates": 0,
        "url_pattern_skip": 0, "undated_not_gazette": 0,
        "undated_cap_exceeded": 0, "over_source_cap": 0,
        "dates_flooded": 0, "kept_undated": 0,
        "fetched": 0, "failed": 0,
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
    sources_skipped = sum(1 for c in per_source.values() if c.skip_reason is not None)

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
        "Run %d finished: found=%d new=%d filtered=%d fetched=%d failed=%d "
        "(budget %d/%d%s)",
        run_id, totals["found"], totals["new"], totals["filtered"],
        totals["fetched"], totals["failed"], budget.used, budget.max,
        f", exhausted during {budget_exhausted_during}"
        if budget_exhausted_during else "",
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
        sweep=sweep,
    )