"""Smoke tests for the Codex Scout foundations (Part 1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout import config, db, urlutil


def test_schema_columns_in_required_order() -> None:
    schema = config.get_schema()
    assert schema["columns"] == [
        "Event ID",
        "Date Added",
        "Policy Title",
        "Short Title",
        "Country",
        "Region",
        "Organization",
        "Editorial Pillar",
        "Domain",
        "Instrument Type",
        "Affected Sectors",
        "Adoption Date",
        "Implementation Date",
        "Executive Summary",
        "Keywords",
        "Official Source URL",
    ]


def test_vocabularies_present_and_lists() -> None:
    vocab = config.get_schema()["vocabularies"]
    for key in (
        "countries",
        "regions",
        "pillars",
        "domains",
        "instrument_types",
        "affected_sectors",
    ):
        assert key in vocab
        assert isinstance(vocab[key], list)


def test_schema_criteria_and_temporal_scope() -> None:
    schema = config.get_schema()
    assert len(schema["criteria"]) == 6
    assert "2026-01-01" in schema["temporal_scope"]


def test_rubrics_validation_policy_words_load() -> None:
    rubrics = config.get_rubrics()
    assert "adoption_test" in rubrics
    assert "pillar_rubric" in rubrics
    assert "summary_rule" in rubrics

    validation = config.get_validation()
    assert "hard_rules" in validation
    assert "soft_rules" in validation
    assert isinstance(validation["learning_mode"]["enabled"], bool)
    words = config.get_policy_words()
    assert "languages" in words
    assert "en" in words["languages"]


def test_settings_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("MAX_REQUESTS_PER_RUN", "17")
    monkeypatch.setenv("MAX_COST_USD_PER_RUN", "1.25")
    monkeypatch.setenv("LOOKBACK_DAYS", "3")
    settings = config.get_settings()
    assert settings["model_name"] is None
    assert settings["max_requests_per_run"] == 17
    assert settings["max_cost_usd_per_run"] == 1.25
    assert settings["lookback_days"] == 3


def test_normalize_url_strips_tracking_and_default_port() -> None:
    assert (
        urlutil.normalize_url("https://www.Example.gov.bn/path/?utm_source=x")
        == "https://example.gov.bn/path"
    )
    assert urlutil.normalize_url("example.gov.bn") == "http://example.gov.bn/"
    assert urlutil.normalize_url("https://example.gov.bn:443/foo") == "https://example.gov.bn/foo"
    assert urlutil.normalize_url("") == ""


def test_derive_domain() -> None:
    assert urlutil.derive_domain("https://www.agc.gov.bn/page") == "agc.gov.bn"
    assert urlutil.derive_domain("https://agc.gov.bn/") == "agc.gov.bn"
    assert urlutil.derive_domain("") == ""


def test_normalize_name() -> None:
    assert urlutil.normalize_name("  Brunei  PMO  ") == "brunei pmo"
    assert urlutil.normalize_name("") == ""


def test_init_db_creates_all_tables(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        rows = database.query(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    names = {row["name"] for row in rows}
    expected = {
        "sources",
        "runs",
        "candidates",
        "classifications",
        "events",
        "event_sources",
        "audit_log",
        "export_batches",
        "legacy_rows",
        "domain_suggestions",
        "schema_migrations",
    }
    assert expected.issubset(names)


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    db.init_db(path)
    db.init_db(path)
    with db.Database(path) as database:
        rows = database.query("SELECT version FROM schema_migrations")
    versions = [row["version"] for row in rows]
    assert versions.count(1) == 1


def test_database_insert_update_get(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.insert(
            "sources",
            {"name": "Test Source", "url": "https://example.gov.bn"},
        )
        assert sid > 0
        row = database.get("sources", {"source_id": sid})
        assert row is not None
        assert row["name"] == "Test Source"

        updated = database.update(
            "sources", {"source_id": sid}, {"tier": "1"}
        )
        assert updated == 1
        row2 = database.get("sources", {"source_id": sid})
        assert row2["tier"] == "1"


def test_database_rejects_unknown_table(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        with pytest.raises(ValueError):
            database.insert("not_a_table", {"x": 1})


# --- T1: sweeps, coverage, cost ledger --------------------------------


def _sweep_id(database: db.Database, lane: str = "registry") -> int:
    return database.insert(
        "sweeps", {"lane": lane, "created_at": db._utcnow()}
    )


def test_t1_init_db_twice_creates_sweep_cost_tables(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    db.init_db(path)
    db.init_db(path)
    with db.Database(path) as database:
        rows = database.query(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('sweeps','sweep_coverage','cost_ledger','schema_migrations')"
        )
    names = {row["name"] for row in rows}
    assert names == {
        "sweeps",
        "sweep_coverage",
        "cost_ledger",
        "schema_migrations",
    }


def test_t2_schema_migrations_has_version_2_once(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    db.init_db(path)
    db.init_db(path)
    with db.Database(path) as database:
        rows = database.query(
            "SELECT version, name FROM schema_migrations WHERE version = 2"
        )
    assert len(rows) == 1
    assert rows[0]["name"] == "sweeps_and_costs"


def test_t3_candidate_survives_second_init_db(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    db.init_db(path)
    with db.Database(path) as database:
        cid = database.insert(
            "candidates",
            {
                "url": "https://example.gov.bn/a",
                "title": "A",
                "discovered_via": "rss",
            },
        )
    db.init_db(path)
    with db.Database(path) as database:
        row = database.get("candidates", {"candidate_id": cid})
    assert row is not None
    assert row["url"] == "https://example.gov.bn/a"
    assert row["title"] == "A"
    assert row["discovered_via"] == "rss"
    assert row["lane"] == "registry"


def test_t4_upgrade_existing_rows_get_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "codex.db"
    original = db.MIGRATIONS
    legacy = [
        ("u-inbox", "inbox"),
        ("u-rss", "rss"),
        ("u-sitemap", "sitemap"),
        ("u-page", "page_change"),
        ("u-null", None),
        ("u-weird", "weird"),
    ]
    with monkeypatch.context() as m:
        m.setattr(db, "MIGRATIONS", [original[0]])
        db.init_db(path)
        with db.Database(path) as database:
            for url, via in legacy:
                database.query(
                    "INSERT INTO candidates (url, discovered_via) VALUES (?, ?)",
                    (url, via),
                )

    db.init_db(path)
    with db.Database(path) as database:
        rows = database.query(
            "SELECT url, lane FROM candidates ORDER BY candidate_id"
        )
    lanes = {row["url"]: row["lane"] for row in rows}
    assert lanes["u-inbox"] == "inbox"
    assert lanes["u-rss"] == "registry"
    assert lanes["u-sitemap"] == "registry"
    assert lanes["u-page"] == "registry"
    assert lanes["u-null"] is None
    assert lanes["u-weird"] is None


def test_t5_try_close_sweep_pending_false(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A"])
        assert database.try_close_sweep(sid) is False
        sweep = database.get("sweeps", {"sweep_id": sid})
    assert sweep["status"] == "open"


def test_t6_try_close_sweep_error_false(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A"])
        database.mark_country_error(sid, "A", "boom")
        assert database.try_close_sweep(sid) is False


def test_t7_try_close_sweep_no_coverage_false(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = _sweep_id(database)
        assert database.try_close_sweep(sid) is False


def test_t8_try_close_sweep_all_done_true(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A", "B"])
        database.mark_country_done(sid, "A")
        database.mark_country_done(sid, "B")
        assert database.try_close_sweep(sid) is True
        sweep = database.get("sweeps", {"sweep_id": sid})
    assert sweep["status"] == "complete"
    assert sweep["completed_at"] is not None


def test_t9_list_unfinished_countries(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep(
            "registry", ["A", "B", "C", "D"]
        )
        database.mark_country_done(sid, "A")
        database.mark_country_error(sid, "B", "x")
        assert database.list_unfinished_countries(sid) == ["B", "C", "D"]


def test_t10_get_or_create_open_sweep_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid1 = database.get_or_create_open_sweep("registry", ["A", "B"])
        sid2 = database.get_or_create_open_sweep("registry", ["A", "B"])
        assert sid1 == sid2
        rows = database.query(
            "SELECT COUNT(*) AS n FROM sweep_coverage WHERE sweep_id = ?",
            (sid1,),
        )
    assert rows[0]["n"] == 2


def test_t11_extra_country_added_pending(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A", "B"])
        database.mark_country_done(sid, "A")
        sid_again = database.get_or_create_open_sweep(
            "registry", ["A", "B", "C"]
        )
        assert sid_again == sid
        rows = database.query(
            "SELECT country, status FROM sweep_coverage "
            "WHERE sweep_id = ? ORDER BY id",
            (sid,),
        )
    assert {row["country"]: row["status"] for row in rows} == {
        "A": "done",
        "B": "pending",
        "C": "pending",
    }


def test_t12_mark_country_helpers(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A", "B"])

        database.mark_country_done(sid, "A", {"found": 3})
        row = database.get(
            "sweep_coverage", {"sweep_id": sid, "country": "A"}
        )
        assert row["status"] == "done"
        assert row["counts_json"] == json.dumps({"found": 3})
        assert row["finished_at"] is not None
        assert row["last_error"] is None

        database.mark_country_error(sid, "B", "boom")
        row = database.get(
            "sweep_coverage", {"sweep_id": sid, "country": "B"}
        )
        assert row["status"] == "error"
        assert row["last_error"] == "boom"
        assert row["finished_at"] is not None

        database.mark_country_pending(sid, "B")
        row = database.get(
            "sweep_coverage", {"sweep_id": sid, "country": "B"}
        )
        assert row["status"] == "pending"
        assert row["started_at"] is not None
        assert row["finished_at"] is None
        assert row["last_error"] is None


def test_t13_record_cost_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        cid = database.insert(
            "candidates", {"url": "https://x", "discovered_via": "rss"}
        )
        cost_id = database.record_cost(
            "deepseek", "registry", None, cid, 42, 0.0123
        )
        row = database.get("cost_ledger", {"id": cost_id})
    assert row["provider"] == "deepseek"
    assert row["lane"] == "registry"
    assert row["run_id"] is None
    assert row["candidate_id"] == cid
    assert row["units"] == 42
    assert abs(row["amount_usd"] - 0.0123) < 1e-9
    assert row["created_at"]


def test_t14_record_cost_all_provider_lane_combos(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        for provider in ("deepseek", "perplexity"):
            for lane in ("registry", "inbox", "search"):
                cost_id = database.record_cost(
                    provider, lane, None, None, 1, 0.01
                )
                row = database.get("cost_ledger", {"id": cost_id})
                assert row["provider"] == provider
                assert row["lane"] == lane


def test_t15_bad_provider_lane_status_raise(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        with pytest.raises(Exception):
            database.record_cost("other", "registry", None, None, 1, 0.0)
        with pytest.raises(Exception):
            database.record_cost("deepseek", "bogus", None, None, 1, 0.0)
        with pytest.raises(Exception):
            database.insert(
                "sweeps",
                {
                    "lane": "registry",
                    "status": "bad",
                    "created_at": db._utcnow(),
                },
            )


def test_t16_duplicate_coverage_raises(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        sid = database.get_or_create_open_sweep("registry", ["A"])
        with pytest.raises(Exception):
            database.insert(
                "sweep_coverage",
                {
                    "sweep_id": sid,
                    "lane": "registry",
                    "country": "A",
                    "status": "pending",
                },
            )


def test_t17_second_open_sweep_same_lane_raises(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        database.get_or_create_open_sweep("registry", ["A"])
        with pytest.raises(Exception):
            database.insert(
                "sweeps", {"lane": "registry", "created_at": db._utcnow()}
            )


def test_t18_published_at_unknown_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        cid = database.insert(
            "candidates",
            {
                "url": "https://x",
                "published_at": "unknown",
                "discovered_via": "rss",
            },
        )
        row = database.get("candidates", {"candidate_id": cid})
    assert row["published_at"] == "unknown"


def test_t19_insert_auto_lane(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        cid_rss = database.insert(
            "candidates", {"url": "https://x1", "discovered_via": "rss"}
        )
        cid_inbox = database.insert(
            "candidates", {"url": "https://x2", "discovered_via": "inbox"}
        )
        cid_weird = database.insert(
            "candidates", {"url": "https://x3", "discovered_via": "weird"}
        )
        cid_explicit = database.insert(
            "candidates",
            {
                "url": "https://x4",
                "discovered_via": "rss",
                "lane": "web_search",
            },
        )
        rows = database.query(
            "SELECT candidate_id, lane FROM candidates ORDER BY candidate_id"
        )
    lanes = {row["candidate_id"]: row["lane"] for row in rows}
    assert lanes[cid_rss] == "registry"
    assert lanes[cid_inbox] == "inbox"
    assert lanes[cid_weird] is None
    assert lanes[cid_explicit] == "web_search"


def test_t20_candidate_bad_lane_raises_none_accepted(tmp_path: Path) -> None:
    path = tmp_path / "codex.db"
    with db.Database(path) as database:
        with pytest.raises(Exception):
            database.insert(
                "candidates",
                {
                    "url": "https://x",
                    "discovered_via": "rss",
                    "lane": "bogus",
                },
            )
        cid = database.insert(
            "candidates",
            {
                "url": "https://y",
                "discovered_via": "rss",
                "lane": None,
            },
        )
        row = database.get("candidates", {"candidate_id": cid})
    assert row["lane"] is None