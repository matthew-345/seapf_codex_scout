"""Tests for T2 sweep orchestration (fair-share budget, pause/resume)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scout.db import Database
from scout import pipeline


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def add_source(
    db: Database, *, name: str, country: str | None,
    method: str = "rss", feed_url: str = "http://example.com/feed",
    url: str = "http://example.com", last_checked: str | None = None,
) -> int:
    return db.insert("sources", {
        "name": name,
        "country": country,
        "method": method,
        "feed_url": feed_url,
        "url": url,
        "last_checked": last_checked,
    })


@pytest.fixture
def patch_settings(monkeypatch):
    def _set(**overrides):
        defaults = {
            "max_requests_per_run": 100,
            "min_units_per_country": 3,
            "lookback_days": 14,
        }
        defaults.update(overrides)
        monkeypatch.setattr(pipeline, "get_settings", lambda: defaults)
        return defaults
    return _set


@pytest.fixture(autouse=True)
def patch_pipeline(monkeypatch):
    """Patch every external dependency pipeline.run_scout uses."""
    monkeypatch.setattr(pipeline, "get_validation", lambda: {"learning_mode": False})
    monkeypatch.setattr(pipeline, "get_prefilter_config", lambda: {
        "untrustworthy_date": {"min_candidates": 20, "same_date_pct": 90},
        "gazette_type_keywords": [],
        "per_source_cap": 50,
        "url_skip_patterns": [],
    })
    monkeypatch.setattr(pipeline, "get_policy_words", lambda: {})
    monkeypatch.setattr(
        pipeline, "FetchConfig",
        MagicMock(from_settings=lambda s: MagicMock()),
    )
    monkeypatch.setattr(
        pipeline, "HostRateLimiter",
        MagicMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(pipeline, "fetch", MagicMock(return_value=MagicMock(
        status="fetched",
        to_candidate_update=lambda now: {"stage": "fetched", "fetched_at": now},
    )))

    class _NoopAdapter:
        def __init__(self, *a, **k):
            pass
        def discover(self, source, rate_limiter=None):
            return MagicMock(health="ok", candidates=[])

    class _NoopInbox:
        def __init__(self, *a, **k):
            pass
        def discover(self, rate_limiter=None):
            return MagicMock(health="ok", candidates=[])

    monkeypatch.setattr(pipeline, "RssAdapter", _NoopAdapter)
    monkeypatch.setattr(pipeline, "SitemapAdapter", _NoopAdapter)
    monkeypatch.setattr(pipeline, "PageChangeAdapter", _NoopAdapter)
    monkeypatch.setattr(pipeline, "UrlInboxAdapter", _NoopInbox)


@pytest.fixture
def mock_adapters(monkeypatch):
    """Install custom adapter behaviour. `behaviour` is either a dict keyed
    by source_id / source name, or a callable(source) -> dict."""
    def _set(behaviour):
        class _A:
            def __init__(self, *a, **k):
                pass
            def discover(self, source, rate_limiter=None):
                if callable(behaviour):
                    b = behaviour(source)
                else:
                    b = behaviour.get(source.get("source_id"),
                                      behaviour.get(source.get("name"), {}))
                if b.get("raise"):
                    raise b.get("error", RuntimeError("boom"))
                return MagicMock(
                    health=b.get("health", "ok"),
                    candidates=b.get("candidates", []),
                )

        class _I:
            def __init__(self, *a, **k):
                pass
            def discover(self, rate_limiter=None):
                return MagicMock(health="ok", candidates=[])

        monkeypatch.setattr(pipeline, "RssAdapter", _A)
        monkeypatch.setattr(pipeline, "SitemapAdapter", _A)
        monkeypatch.setattr(pipeline, "PageChangeAdapter", _A)
        monkeypatch.setattr(pipeline, "UrlInboxAdapter", _I)
    return _set


def _by_country(summary) -> dict:
    return {c["country"]: c for c in summary.sweep["countries"]}


# ---------------------------------------------------------------------------
# s1 - country list includes non-country values (ASEAN)
# ---------------------------------------------------------------------------
def test_s1_country_list_includes_asean(db, patch_settings):
    patch_settings()
    add_source(db, name="A", country="ASEAN")
    add_source(db, name="B", country="Vietnam")
    add_source(db, name="C", country="Vietnam")

    summary = pipeline.run_scout(database=db)

    countries = [c["country"] for c in summary.sweep["countries"]]
    assert "ASEAN" in countries
    assert "Vietnam" in countries
    assert countries.count("Vietnam") == 1
    assert len(countries) == 2


# ---------------------------------------------------------------------------
# s2 - order by oldest last_checked; NULL first; ties by name
# ---------------------------------------------------------------------------
def test_s2_order_by_oldest_last_checked(db, patch_settings):
    patch_settings()
    # Albania: never checked -> first.
    # Malaysia / Yemen tie on 2024-01-01 -> tie broken by name.
    # Afghanistan: newest -> last.
    # Overall order [Albania, Malaysia, Yemen, Afghanistan] is not alphabetical.
    add_source(db, name="A", country="Albania", last_checked=None)
    add_source(db, name="M", country="Malaysia",
               last_checked="2024-01-01T00:00:00Z")
    add_source(db, name="Y", country="Yemen",
               last_checked="2024-01-01T00:00:00Z")
    add_source(db, name="Af", country="Afghanistan",
               last_checked="2025-01-01T00:00:00Z")

    summary = pipeline.run_scout(database=db)
    order = [c["country"] for c in summary.sweep["countries"]]
    assert order[0] == "Albania"        # NULL first
    assert order[1] == "Malaysia"       # tie by name
    assert order[2] == "Yemen"
    assert order[3] == "Afghanistan"    # newest last
    assert order != sorted(order)


# ---------------------------------------------------------------------------
# s3 - source order within a country: NULL first, then oldest
# ---------------------------------------------------------------------------
def test_s3_source_order_within_country(db, patch_settings):
    patch_settings(max_requests_per_run=10, min_units_per_country=10)
    s1 = add_source(db, name="V1", country="Vietnam",
                    last_checked="2026-01-03T00:00:00Z")
    s2 = add_source(db, name="V2", country="Vietnam", last_checked=None)
    s3 = add_source(db, name="V3", country="Vietnam",
                    last_checked="2026-01-01T00:00:00Z")

    pipeline.run_scout(database=db)

    row = db.query(
        "SELECT counts_json FROM sweep_coverage WHERE country='Vietnam'"
    )[0]
    done = json.loads(row["counts_json"])["source_ids_done"]
    assert done == [s2, s3, s1]


# ---------------------------------------------------------------------------
# s4 - fair share: budget 30 / 10 countries
# ---------------------------------------------------------------------------
def test_s4_fair_share_every_country_touched(db, patch_settings):
    patch_settings(max_requests_per_run=30, min_units_per_country=3)
    for i in range(10):
        for j in range(5):
            add_source(db, name=f"C{i}S{j}", country=f"Country{i:02d}")

    summary = pipeline.run_scout(database=db)

    for c in summary.sweep["countries"]:
        assert c["sources_attempted"] >= 1, f"{c['country']} untouched"
        assert c["raw_status"] == "pending"
    assert summary.budget_used <= 30


# ---------------------------------------------------------------------------
# s5 - leftover flows forward
# ---------------------------------------------------------------------------
def test_s5_leftover_flows_forward(db, patch_settings):
    patch_settings(max_requests_per_run=20, min_units_per_country=3)
    add_source(db, name="A1", country="Alpha")
    for i in range(20):
        add_source(db, name=f"B{i}", country="Beta")

    summary = pipeline.run_scout(database=db)
    by = _by_country(summary)
    assert by["Alpha"]["sources_attempted"] == 1
    assert by["Alpha"]["raw_status"] == "done"
    assert by["Beta"]["sources_attempted"] >= 3
    assert summary.budget_used == 20


# ---------------------------------------------------------------------------
# s6 - remaining_budget 0: each country still attempts its first source
# ---------------------------------------------------------------------------
def test_s6_zero_budget_still_attempts_first_source(db, patch_settings):
    patch_settings(max_requests_per_run=0, min_units_per_country=3)
    # Two sources per country so attempting one leaves the country pending.
    for i in range(3):
        add_source(db, name=f"C{i}S1", country=f"Country{i}")
        add_source(db, name=f"C{i}S2", country=f"Country{i}")

    summary = pipeline.run_scout(database=db)
    for c in summary.sweep["countries"]:
        assert c["sources_attempted"] >= 1, f"{c['country']} got 0"
        assert c["raw_status"] == "pending"
    assert summary.budget_used == 0


# ---------------------------------------------------------------------------
# s7 - pause and resume
# ---------------------------------------------------------------------------
def test_s7_pause_and_resume(db, patch_settings):
    patch_settings(max_requests_per_run=2, min_units_per_country=2)
    s1 = add_source(db, name="A1", country="Alpha")
    s2 = add_source(db, name="A2", country="Alpha")
    s3 = add_source(db, name="A3", country="Alpha")

    summary1 = pipeline.run_scout(database=db)
    by1 = _by_country(summary1)
    assert by1["Alpha"]["sources_attempted"] == 2
    assert by1["Alpha"]["raw_status"] == "pending"

    progress = json.loads(
        db.query(
            "SELECT counts_json FROM sweep_coverage WHERE country='Alpha'"
        )[0]["counts_json"]
    )
    assert len(progress["source_ids_done"]) == 2
    assert progress["sources_attempted"] == 2

    summary2 = pipeline.run_scout(database=db)
    by2 = _by_country(summary2)
    assert by2["Alpha"]["sources_attempted"] == 3
    assert by2["Alpha"]["raw_status"] == "done"


# ---------------------------------------------------------------------------
# s8 - a raising source counts as attempted
# ---------------------------------------------------------------------------
def test_s8_source_error_counts_as_attempted(db, patch_settings, mock_adapters):
    patch_settings(max_requests_per_run=10, min_units_per_country=3)
    s1 = add_source(db, name="A1", country="Alpha")
    s2 = add_source(db, name="A2", country="Alpha")

    mock_adapters(lambda source: {"raise": True} if source.get("name") == "A2" else {})

    summary = pipeline.run_scout(database=db)
    by = _by_country(summary)
    assert by["Alpha"]["sources_attempted"] == 2
    assert by["Alpha"]["raw_status"] == "done"
    assert summary.errors  # recorded


# ---------------------------------------------------------------------------
# s9 - country-level exception marks error; next country still runs
# ---------------------------------------------------------------------------
def test_s9_country_exception_marks_error_continues(db, patch_settings, monkeypatch):
    patch_settings(max_requests_per_run=20, min_units_per_country=3)
    add_source(db, name="A1", country="Alpha")
    add_source(db, name="B1", country="Beta")

    original = pipeline._process_country

    def patched(**kwargs):
        if kwargs["country"] == "Alpha":
            raise RuntimeError("boom")
        return original(**kwargs)

    monkeypatch.setattr(pipeline, "_process_country", patched)

    summary = pipeline.run_scout(database=db)
    by = _by_country(summary)
    assert by["Alpha"]["raw_status"] == "error"
    assert by["Beta"]["sources_attempted"] >= 1
    assert by["Beta"]["raw_status"] == "done"


# ---------------------------------------------------------------------------
# s10 - manual only country
# ---------------------------------------------------------------------------
def test_s10_manual_only(db, patch_settings):
    patch_settings(max_requests_per_run=10, min_units_per_country=3)
    add_source(db, name="M1", country="Manualland", method="manual",
               url="http://example.com", feed_url=None)

    summary = pipeline.run_scout(database=db)
    by = _by_country(summary)
    assert by["Manualland"]["manual_only"] is True
    assert by["Manualland"]["status"] == "manual only"
    assert by["Manualland"]["sources_attempted"] == 0


# ---------------------------------------------------------------------------
# s11 - new sweep after close
# ---------------------------------------------------------------------------
def test_s11_new_sweep_after_close(db, patch_settings):
    patch_settings(max_requests_per_run=10, min_units_per_country=3)
    add_source(db, name="A1", country="Alpha")

    summary1 = pipeline.run_scout(database=db)
    assert summary1.sweep["complete"] is True
    first_sweep_id = summary1.sweep["sweep_id"]

    add_source(db, name="B1", country="Beta")
    summary2 = pipeline.run_scout(database=db)
    assert summary2.sweep["sweep_id"] != first_sweep_id
    assert summary2.sweep["sweep_id"] > first_sweep_id
    assert "Beta" in [c["country"] for c in summary2.sweep["countries"]]


# ---------------------------------------------------------------------------
# s12 - --until-complete loops, stops at --max-runs
# ---------------------------------------------------------------------------
def test_s12_until_complete_loops_until_complete(monkeypatch):
    from tools import run_scout

    calls: list[int] = []

    def fake_run_scout(**kwargs):
        calls.append(1)
        complete = len(calls) >= 3
        summary = MagicMock()
        summary.run_id = len(calls)
        summary.started_at = summary.finished_at = "2026-01-01"
        summary.learning_mode = False
        summary.budget_used = 1
        summary.budget_max = 1
        summary.budget_exhausted_during = None
        summary.totals = {}
        summary.counts = {"inbox": {}, "per_source": {}}
        summary.errors = []
        summary.sweep = {
            "sweep_id": 1,
            "complete": complete,
            "countries_done": 3 if complete else 0,
            "countries_total": 3,
            "countries": [],
            "budget_used": 1,
            "budget_max": 1,
            "unfinished": [] if complete else ["A", "B", "C"],
        }
        summary.to_dict = lambda: {}
        return summary

    monkeypatch.setattr(run_scout.pipeline, "run_scout", fake_run_scout)
    monkeypatch.setattr(run_scout, "_write_last_run",
                        lambda s: Path("/tmp/last_run.json"))

    rc = run_scout.main(["--until-complete"])
    assert rc == 0
    assert len(calls) == 3


def test_s12b_until_complete_stops_at_max_runs(monkeypatch, capsys):
    from tools import run_scout

    calls: list[int] = []

    def fake_run_scout(**kwargs):
        calls.append(1)
        summary = MagicMock()
        summary.run_id = len(calls)
        summary.started_at = summary.finished_at = "2026-01-01"
        summary.learning_mode = False
        summary.budget_used = 0
        summary.budget_max = 0
        summary.budget_exhausted_during = None
        summary.totals = {}
        summary.counts = {"inbox": {}, "per_source": {}}
        summary.errors = []
        summary.sweep = {
            "sweep_id": 1,
            "complete": False,
            "countries_done": 0,
            "countries_total": 3,
            "countries": [],
            "budget_used": 0,
            "budget_max": 0,
            "unfinished": ["A", "B", "C"],
        }
        summary.to_dict = lambda: {}
        return summary

    monkeypatch.setattr(run_scout.pipeline, "run_scout", fake_run_scout)
    monkeypatch.setattr(run_scout, "_write_last_run",
                        lambda s: Path("/tmp/last_run.json"))

    rc = run_scout.main(["--until-complete", "--max-runs", "2"])
    captured = capsys.readouterr()
    assert len(calls) == 2
    assert "max-runs" in captured.out
    assert rc == 0


# ---------------------------------------------------------------------------
# s13 - sweep report prints COMPLETE vs INCOMPLETE
# ---------------------------------------------------------------------------
def test_s13_report_complete_vs_incomplete(capsys):
    from tools import run_scout

    complete = MagicMock()
    complete.sweep = {
        "sweep_id": 7, "complete": True, "countries_done": 2,
        "countries_total": 2, "budget_used": 5, "budget_max": 10,
        "countries": [
            {"country": "Alpha", "status": "done", "sources_attempted": 2,
             "sources_total": 2, "units_spent": 2},
            {"country": "Beta", "status": "done", "sources_attempted": 1,
             "sources_total": 1, "units_spent": 3},
        ],
        "unfinished": [],
    }
    run_scout._print_sweep_report(complete)
    out = capsys.readouterr().out
    assert "COMPLETE" in out
    assert "INCOMPLETE" not in out
    assert "WARNING" not in out

    incomplete = MagicMock()
    incomplete.sweep = {
        "sweep_id": 8, "complete": False, "countries_done": 1,
        "countries_total": 3, "budget_used": 3, "budget_max": 3,
        "countries": [
            {"country": "Alpha", "status": "done", "sources_attempted": 1,
             "sources_total": 1, "units_spent": 1},
            {"country": "Beta", "status": "pending", "sources_attempted": 1,
             "sources_total": 4, "units_spent": 1},
            {"country": "Gamma", "status": "pending", "sources_attempted": 1,
             "sources_total": 5, "units_spent": 1},
        ],
        "unfinished": ["Beta", "Gamma"],
    }
    run_scout._print_sweep_report(incomplete)
    out = capsys.readouterr().out
    assert "INCOMPLETE: 1 of 3 countries done" in out
    assert "WARNING" in out
    assert "Beta" in out
    assert "Gamma" in out


# ---------------------------------------------------------------------------
# s14 - backlog drain runs after discovery, gets only leftovers
# ---------------------------------------------------------------------------
def test_s14_backlog_gets_only_leftover_budget(db, patch_settings):
    patch_settings(max_requests_per_run=2, min_units_per_country=1)
    db.insert("candidates", {
        "url": "http://backlog.example.com",
        "stage": "new",
        "source_id": None,
    })
    add_source(db, name="A1", country="Alpha")
    add_source(db, name="B1", country="Beta")

    summary = pipeline.run_scout(database=db)
    row = db.query(
        "SELECT stage FROM candidates WHERE url='http://backlog.example.com'"
    )[0]
    assert row["stage"] == "new"  # no budget left for backlog
    assert summary.budget_used == 2


def test_s14b_backlog_runs_with_leftover(db, patch_settings):
    patch_settings(max_requests_per_run=10, min_units_per_country=1)
    db.insert("candidates", {
        "url": "http://backlog.example.com",
        "stage": "new",
        "source_id": None,
    })
    add_source(db, name="A1", country="Alpha")

    summary = pipeline.run_scout(database=db)
    row = db.query(
        "SELECT stage FROM candidates WHERE url='http://backlog.example.com'"
    )[0]
    assert row["stage"] == "fetched"
    # 1 for Alpha's source, 1 for the inbox, 1 for the backlog fetch.
    assert summary.budget_used == 3


# ---------------------------------------------------------------------------
# s15 - --plan-only makes no writes and no network calls
# ---------------------------------------------------------------------------
def test_s15_plan_only_no_writes_no_network(monkeypatch, capsys, tmp_path):
    db_path = tmp_path / "test.db"
    seed = Database(db_path)
    add_source(seed, name="A", country="Alpha")
    add_source(seed, name="B", country="Beta")
    seed.close()

    from tools import run_scout

    monkeypatch.setattr(
        run_scout.pipeline, "Database", lambda: Database(db_path)
    )
    monkeypatch.setattr(run_scout.pipeline, "get_settings", lambda: {
        "max_requests_per_run": 100,
        "min_units_per_country": 3,
    })

    rc = run_scout.main(["--plan-only"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Alpha" in out
    assert "Beta" in out

    check = Database(db_path)
    try:
        assert check.query("SELECT COUNT(*) AS c FROM sweeps")[0]["c"] == 0
        assert check.query(
            "SELECT COUNT(*) AS c FROM sweep_coverage"
        )[0]["c"] == 0
    finally:
        check.close()