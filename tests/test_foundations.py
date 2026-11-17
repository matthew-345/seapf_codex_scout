"""Smoke tests for the Codex Scout foundations (Part 1)."""
from __future__ import annotations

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
    assert isinstance(validation["learning_mode"], bool)

    words = config.get_policy_words()
    assert "languages" in words
    assert "en" in words["languages"]


def test_settings_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("MAX_REQUESTS_PER_RUN", "17")
    monkeypatch.setenv("MAX_COST_USD_PER_RUN", "1.25")
    monkeypatch.setenv("LOOKBACK_DAYS", "3")
    settings = config.get_settings()
    assert settings["model_name"] == "test-model"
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