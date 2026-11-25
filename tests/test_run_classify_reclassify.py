"""Offline tests for --reclassify candidate selection and safety.

Reuses the seeding helpers from tests/test_run_classify.py. No network,
temp database only, classify/extract are faked.
"""
from __future__ import annotations

import json

import pytest

from scout.db import Database

import tools.run_classify as runner
from tests.test_run_classify import (
    ARTICLE_TEXT,
    _seed_candidate,
    _seed_source,
)

V1 = json.dumps({"pass1": "pass1_v1", "pass2": "pass2_v1"}, sort_keys=True)
V2 = json.dumps({"pass1": "pass1_v2", "pass2": "pass2_v2"}, sort_keys=True)
V3 = json.dumps({"pass1": "pass1_v3", "pass2": "pass2_v2"}, sort_keys=True)


class _P1:
    passed = True
    reason = "passed"
    cost_usd = 0.0

    def to_dict(self):
        return {"ok": True}


class _P2:
    ok = True
    flags = []
    cost_usd = 0.0

    def to_dict(self):
        return {"ok": True}


def _fake_classify(**kw):
    return _P1()


def _fake_extract(**kw):
    return _P2()


def _write_text(tmp_path, name):
    p = tmp_path / name
    p.write_text(ARTICLE_TEXT, encoding="utf-8")
    return str(p)


def _seed_classification(db, cid, version, model="deepseek-chat"):
    db.insert("classifications", {
        "candidate_id": cid,
        "pass1_json": "{}",
        "pass2_json": "{}",
        "model": model,
        "prompt_version": version,
        "created_at": "2026-01-01T00:00:00Z",
    })


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    db = Database(db_path)

    sid = _seed_source(db)
    ids = {}
    ids["new1"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "n1.txt"),
        stage="fetched",
    )
    ids["new2"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "n2.txt"),
        stage="fetched",
    )
    ids["v1a"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "a.txt"),
        stage="classified",
    )
    ids["v1b"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "b.txt"),
        stage="classified",
    )
    ids["v1c"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "c.txt"),
        stage="classified",
    )
    ids["v2"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "d.txt"),
        stage="classified",
    )
    ids["missing"] = _seed_candidate(
        db,
        source_id=sid,
        text_path=str(tmp_path / "does_not_exist.txt"),
        stage="classified",
    )
    ids["failed"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "f.txt"),
        stage="failed",
    )
    ids["filtered"] = _seed_candidate(
        db, source_id=sid, text_path=_write_text(tmp_path, "g.txt"),
        stage="filtered",
    )
    for key in ("v1a", "v1b", "v1c", "missing"):
        _seed_classification(db, ids[key], V1)
    _seed_classification(db, ids["v2"], V2)
    db.close()

    # Each run gets its own fresh connection to the same file.
    monkeypatch.setattr(runner, "Database", lambda: Database(db_path))
    monkeypatch.setattr(runner, "classify_candidate", _fake_classify)
    monkeypatch.setattr(runner, "extract_candidate", _fake_extract)
    monkeypatch.setattr(runner, "get_provider", lambda *a, **k: object())
    monkeypatch.setattr(runner, "get_settings", lambda: {})
    monkeypatch.setattr(runner, "get_schema", lambda: {})
    monkeypatch.setattr(runner, "get_rubrics", lambda: {})
    monkeypatch.setattr(runner, "get_validation", lambda: {})
    monkeypatch.setattr(runner, "get_prompts", lambda name: "prompt")
    monkeypatch.setattr(
        runner,
        "get_llm_config",
        lambda: {
            "default_model": "deepseek-flash",
            "cost_cap_usd": 0.60,
            "pricing": {
                "verified": True,
                "input_per_million_usd": 0.30,
                "output_per_million_usd": 1.20,
            },
        },
    )
    monkeypatch.setattr(runner, "MAX_RECLASSIFY_PER_RUN", 400)

    yield db_path, ids


def _archive_ids(db_path):
    with Database(db_path) as db:
        return [
            int(r["candidate_id"])
            for r in db.query(
                "SELECT candidate_id FROM classifications_archive"
            )
        ]


def test_default_dry_run_only_new(scenario, capsys):
    db_path, ids = scenario
    rc = runner.run(["--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Would classify (new candidates): 2" in out
    assert "Would replace (older prompt_version): 0" in out
    assert "Considered: 2" in out
    assert _archive_ids(db_path) == []


def test_reclassify_dry_run_counts(scenario, capsys):
    db_path, ids = scenario
    rc = runner.run(["--reclassify", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Would classify (new candidates): 2" in out
    assert "Would replace (older prompt_version): 4" in out
    assert "Skipped (already classified): 0" in out
    assert "Skipped (no stored text): 1" in out
    assert "Considered: 7" in out
    assert str(ids["missing"]) in out
    assert _archive_ids(db_path) == []


def test_real_reclassify_archives_and_replaces(scenario, capsys):
    db_path, ids = scenario
    rc = runner.run(
        ["--reclassify", "--yes", "--provider", "deepseek"]
    )
    assert rc == 0
    archived = sorted(_archive_ids(db_path))
    assert archived == sorted([ids["v1a"], ids["v1b"], ids["v1c"], ids["v2"]])
    with Database(db_path) as db:
        for key in ("v1a", "v1b", "v1c", "v2"):
            row = db.get("classifications", {"candidate_id": ids[key]})
            assert row["prompt_version"] == V3
            cand = db.get("candidates", {"candidate_id": ids[key]})
            assert cand["stage"] == "classified"
        assert db.get("classifications", {"candidate_id": ids["v2"]})[
            "prompt_version"
        ] == V3


def test_second_reclassify_is_idempotent(scenario, capsys):
    db_path, ids = scenario
    runner.run(["--reclassify", "--yes", "--provider", "deepseek"])
    before = len(_archive_ids(db_path))
    rc = runner.run(["--reclassify", "--yes", "--provider", "deepseek"])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(_archive_ids(db_path)) == before == 4
    assert "Reclassified (archived): 0" in out


def test_confirmation_aborts(scenario, monkeypatch, capsys):
    db_path, ids = scenario
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    rc = runner.run(["--reclassify", "--provider", "deepseek"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Aborted." in out
    assert _archive_ids(db_path) == []


def test_over_limit_guard_refuses(scenario, monkeypatch, capsys):
    db_path, ids = scenario
    monkeypatch.setattr(runner, "MAX_RECLASSIFY_PER_RUN", 1)
    rc = runner.run(
        ["--reclassify", "--yes", "--provider", "deepseek"]
    )
    out = capsys.readouterr().out
    assert rc == 2
    assert "REFUSING" in out
    assert _archive_ids(db_path) == []


def test_budget_exceeded_stops_midway(scenario, monkeypatch, capsys):
    db_path, ids = scenario
    calls = {"n": 0}

    # Order of classified candidates: new1, new2, v1a, v1b, v1c.
    # Raise on the 4th call so we have processed new1 (insert),
    # new2 (insert), and v1a (archive+replace) before stopping.
    def _boom(**kw):
        calls["n"] += 1
        if calls["n"] == 4:
            raise runner.BudgetExceeded("cap")
        return _P1()

    monkeypatch.setattr(runner, "classify_candidate", _boom)
    rc = runner.run(
        ["--reclassify", "--yes", "--provider", "deepseek"]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "STOPPED: cost cap reached" in out
    assert "Processed: 3" in out
    # Only v1a was archived before the cap hit.
    assert len(_archive_ids(db_path)) == 1
    with Database(db_path) as db:
        v1a = db.get("classifications", {"candidate_id": ids["v1a"]})
        assert v1a["prompt_version"] == V3
        v1b = db.get("classifications", {"candidate_id": ids["v1b"]})
        assert v1b["prompt_version"] == V1  # untouched, still pending