"""Tests for tier application (Task 3). All offline, temp DBs."""
from __future__ import annotations
import pytest
from scout.db import Database, apply_tiers, init_db, proposed_tier_for_source


@pytest.fixture
def db(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    d = Database(db_path)
    yield d
    d.close()


def _add(db, name, type_, url="https://example.gov"):
    return db.insert("sources", {"name": name, "type": type_, "url": url})


def test_type_map_applied(db):
    _add(db, "Ministry A", "Government Ministry")
    _add(db, "News B", "Reputable News")
    _add(db, "IO C", "International Organization")
    rules = {"type_tiers": {"Government Ministry": 1, "Reputable News": 3,
                            "International Organization": 2}, "overrides": []}
    result = apply_tiers(db, rules, dry_run=False)
    assert result["updated"] == 3
    assert sorted(r["tier"] for r in db.query("SELECT tier FROM sources")) == ["1", "2", "3"]


def test_override_wins_over_type(db):
    _add(db, "Cambodia - AKP", "Government Ministry", "https://akp.gov.kh/")
    rules = {"type_tiers": {"Government Ministry": 1},
             "overrides": [{"name": "AKP", "tier": 2, "state_controlled": 1}]}
    apply_tiers(db, rules, dry_run=False)
    row = db.query("SELECT tier, state_controlled FROM sources")[0]
    assert row["tier"] == "2" and row["state_controlled"] == 1


def test_non_null_tier_never_overwritten(db):
    _add(db, "X", "Government Ministry")
    db.update("sources", {"name": "X"}, {"tier": "2"})
    rules = {"type_tiers": {"Government Ministry": 1}, "overrides": []}
    result = apply_tiers(db, rules, dry_run=False)
    assert result["updated"] == 0
    assert db.query("SELECT tier FROM sources")[0]["tier"] == "2"


def test_unmapped_stays_null_and_reported(db):
    _add(db, "X", "Legal / Regulatory")
    rules = {"type_tiers": {"Government Ministry": 1}, "overrides": []}
    result = apply_tiers(db, rules, dry_run=False)
    assert result["updated"] == 0
    assert len(result["left_null"]) == 1
    assert db.query("SELECT tier FROM sources")[0]["tier"] is None


def test_apply_is_idempotent(db):
    _add(db, "X", "Government Ministry")
    rules = {"type_tiers": {"Government Ministry": 1}, "overrides": []}
    assert apply_tiers(db, rules, dry_run=False)["updated"] == 1
    assert apply_tiers(db, rules, dry_run=False)["updated"] == 0
    assert db.query("SELECT tier FROM sources")[0]["tier"] == "1"


def test_dry_run_writes_nothing(db):
    _add(db, "X", "Government Ministry")
    rules = {"type_tiers": {"Government Ministry": 1}, "overrides": []}
    result = apply_tiers(db, rules, dry_run=True)
    assert result["updated"] == 0 and result["would_update"] == 1
    assert db.query("SELECT tier FROM sources")[0]["tier"] is None


def test_backup_refuses_when_exists(tmp_path):
    from tools.apply_tiers import _do_backup
    src = tmp_path / "x.db"; src.write_bytes(b"data")
    bak = tmp_path / "x.db.bak"; bak.write_bytes(b"old")
    assert _do_backup(src, bak) is False
    assert bak.read_bytes() == b"old"


def test_backup_creates_file(tmp_path):
    from tools.apply_tiers import _do_backup
    src = tmp_path / "x.db"; src.write_bytes(b"data")
    bak = tmp_path / "x.db.bak"
    assert _do_backup(src, bak) is True
    assert bak.read_bytes() == b"data"


def test_proposed_tier_prefers_existing():
    row = {"tier": "2", "name": "X", "url": "https://x.gov", "type": "Government Ministry"}
    rules = {"type_tiers": {"Government Ministry": 1}, "overrides": []}
    assert proposed_tier_for_source(row, rules) == ("2", "existing")