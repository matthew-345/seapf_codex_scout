"""Tests for tools/run_classify.py (the Part 6 runner).

Mock provider only. No network. Temp databases only (never data/codex.db).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout.db import Database
from scout.llm import BudgetExceeded, CostTracker, MockProvider

import tools.run_classify as runner


# ---------------------------------------------------------------------------
# Shared constants and payload builders
# ---------------------------------------------------------------------------

EVIDENCE = "The National Assembly adopted Law 123 on 3 March 2026."

ARTICLE_TEXT = (
    "The National Assembly adopted Law 123 on 3 March 2026. "
    "It enters into force immediately and applies to all commercial banks "
    "operating in the country. The law introduces new capital-adequacy "
    "requirements, a deposit-insurance scheme, and a resolution framework "
    "for failing institutions. The Ministry of Economy and Finance will "
    "issue implementing regulations within 90 days. The Governor of the "
    "Central Bank said the reform aligns domestic supervision with "
    "international standards and will take effect from the date of "
    "publication in the official gazette."
)


def _p1_pass(**overrides):
    base = {
        "is_adopted_instrument": True,
        "adoption_evidence": EVIDENCE,
        "criteria_met": [1, 5],
        "exclusion_triggered": None,
        "temporal_ok": True,
        "in_scope_country": True,
        "rationale": "New banking law with significant changes.",
        "confidence": "High",
    }
    base.update(overrides)
    return base


def _p1_reject_not_adopted():
    return _p1_pass(is_adopted_instrument=False)


def _p2_ok(**overrides):
    base = {
        "policy_title": "Banking Law 123",
        "short_title": "KHBank123",
        "country": "Cambodia",
        "region": "Southeast Asia",
        "organization": "National Assembly",
        "editorial_pillar": "Economics",
        "pillar_reason": (
            "Primary objective is banking supervision and market stability."
        ),
        "domain": "Finance & Fiscal Policy",
        "instrument_type": "Legislation",
        "instrument_type_confidence": "High",
        "affected_sectors": ["Finance & Insurance"],
        "adoption_date": "2026-03-03",
        "adoption_date_precision": "day",
        "adoption_date_evidence": EVIDENCE,
        "implementation_date": "2026-03-03",
        "implementation_date_precision": "day",
        "implementation_basis": "immediate",
        "implementation_date_evidence": (
            "It enters into force immediately and applies to all "
            "commercial banks operating in the country."
        ),
        "executive_summary": (
            "Cambodia's National Assembly adopted Law 123 on 3 March 2026. "
            "The law applies to commercial banks operating in the country. "
            "The Ministry of Economy and Finance will issue implementing rules."
        ),
        "keywords": "banking, supervision, capital adequacy, Cambodia",
        "original_language_title": "Law 123",
        "official_document_hint": {
            "instrument_title": "Law 123",
            "number": "123",
            "issuing_body": "National Assembly",
        },
        "confidence": "High",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Database and provider helpers
# ---------------------------------------------------------------------------

def _seed_source(db, *, country="Cambodia", tier="1",
                 state_controlled=0, language="en"):
    return db.insert("sources", {
        "name": "Test Source",
        "url": "https://example.gov.kh/",
        "method": "rss",
        "country": country,
        "tier": tier,
        "state_controlled": state_controlled,
        "language": language,
        "flags": "",
    })


def _seed_candidate(db, *, source_id, text_path, stage="fetched",
                    url=None):
    return db.insert("candidates", {
        "source_id": source_id,
        "url": url or f"https://example.gov.kh/{Path(text_path).name}",
        "title": "T",
        "stage": stage,
        "text_path": str(text_path),
    })


def _write_article(tmp_path, name="article.txt"):
    p = tmp_path / name
    p.write_text(ARTICLE_TEXT, encoding="utf-8")
    return p


def _redirect_database(monkeypatch, db_path: Path):
    """Force the runner to open the temp DB, not data/codex.db."""
    monkeypatch.setattr(
        runner, "Database",
        lambda *a, **kw: Database(db_path),
    )


def _patch_provider(monkeypatch, responses):
    """Replace runner.get_provider with one returning a scripted MockProvider.

    Using this and passing --provider deepseek lets the runner write to the
    temp DB without ever calling DeepSeek.
    """
    tracker = CostTracker(cap_usd=1.0)
    provider = MockProvider(cost_tracker=tracker, responses=list(responses))
    monkeypatch.setattr(
        runner, "get_provider",
        lambda *a, **kw: provider,
    )
    return provider


class _StopAfter(MockProvider):
    """Scripted MockProvider that raises BudgetExceeded after N calls."""

    def __init__(self, *, cost_tracker, responses, stop_after):
        super().__init__(
            cost_tracker=cost_tracker, responses=list(responses),
        )
        self._stop_after = stop_after
        self._n = 0

    def complete_json(self, system, user):
        self._n += 1
        if self._n > self._stop_after:
            raise BudgetExceeded("cap")
        return super().complete_json(system, user)


def _patch_stopping_provider(monkeypatch, responses, stop_after):
    tracker = CostTracker(cap_usd=1.0)
    provider = _StopAfter(
        cost_tracker=tracker,
        responses=responses,
        stop_after=stop_after,
    )
    monkeypatch.setattr(
        runner, "get_provider",
        lambda *a, **kw: provider,
    )
    return provider


# ---------------------------------------------------------------------------
# 1. Dry-run writes nothing and does not change stage
# ---------------------------------------------------------------------------

def test_dry_run_writes_nothing_and_stage_unchanged(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)

    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()),
        json.dumps(_p2_ok()),
    ])

    rc = runner.run(["--dry-run", "--candidate-id", str(cid)])
    assert rc == 0

    with Database(db_path) as db:
        assert db.get("classifications", {"candidate_id": cid}) is None
        cand = db.get("candidates", {"candidate_id": cid})
        assert cand["stage"] == "fetched"


# ---------------------------------------------------------------------------
# 2. Mock provider without --dry-run is refused
# ---------------------------------------------------------------------------

def test_mock_without_dry_run_is_refused(capsys):
    rc = runner.run(["--limit", "1"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "mock provider requires --dry-run" in err


# ---------------------------------------------------------------------------
# 3. Second run does not re-classify candidates with same prompt_version
# ---------------------------------------------------------------------------

def test_second_run_skips_same_prompt_version(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)

    # Run 1: real write.
    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()),
        json.dumps(_p2_ok()),
    ])
    rc1 = runner.run(
        ["--candidate-id", str(cid), "--provider", "deepseek"]
    )
    assert rc1 == 0

    with Database(db_path) as db:
        assert db.get("classifications", {"candidate_id": cid}) is not None

    # Run 2: same candidate, same prompt_version. Must skip.
    provider2 = _patch_provider(monkeypatch, [])
    rc2 = runner.run(
        ["--candidate-id", str(cid), "--provider", "deepseek"]
    )
    assert rc2 == 0

    out = capsys.readouterr().out
    assert "Skipped (same prompt_version): 1" in out
    assert provider2.calls() == []

    with Database(db_path) as db:
        # Still exactly one row.
        rows = db.query(
            "SELECT * FROM classifications WHERE candidate_id = ?",
            [cid],
        )
        assert len(rows) == 1


# ---------------------------------------------------------------------------
# 4. Different prompt_version overwrites and the report says so
# ---------------------------------------------------------------------------

def test_different_prompt_version_overwrites(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    stale_version = json.dumps(
        {"pass1": "pass1_v0", "pass2": "pass2_v0"}, sort_keys=True
    )
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)
        db.insert("classifications", {
            "candidate_id": cid,
            "pass1_json": "{}",
            "pass2_json": None,
            "model": "old-model",
            "prompt_version": stale_version,
            "created_at": "2026-01-01T00:00:00Z",
        })

    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()),
        json.dumps(_p2_ok()),
    ])
    # N2-F: requires --reclassify --yes to touch older classifications.
    rc = runner.run(
        ["--candidate-id", str(cid), "--provider", "deepseek",
         "--reclassify", "--yes"]
    )
    assert rc == 0

    out = capsys.readouterr().out
    assert "Overwritten classifications: 1" in out
    assert "Skipped (same prompt_version): 0" in out
    assert "Reclassified (archived): 1" in out

    expected = json.dumps(
        {"pass1": "pass1_v3", "pass2": "pass2_v2"}, sort_keys=True
    )
    with Database(db_path) as db:
        row = db.get("classifications", {"candidate_id": cid})
        assert row["model"] != "old-model"
        assert row["prompt_version"] == expected
        rows = db.query(
            "SELECT COUNT(*) AS n FROM classifications WHERE candidate_id = ?",
            [cid],
        )
        assert rows[0]["n"] == 1
        # N2-F: old row archived.
        archived = db.query(
            "SELECT * FROM classifications_archive WHERE candidate_id = ?",
            [cid],
        )
        assert len(archived) == 1
        assert archived[0]["prompt_version"] == stale_version
        assert archived[0]["model"] == "old-model"


# ---------------------------------------------------------------------------
# 5. Passed candidates get Pass 2; rejected ones do not
# ---------------------------------------------------------------------------

def test_passed_gets_pass2_rejected_does_not(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    a1 = _write_article(tmp_path, "a1.txt")
    a2 = _write_article(tmp_path, "a2.txt")
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid_pass = _seed_candidate(
            db, source_id=sid, text_path=a1,
            url="https://example.gov.kh/1",
        )
        cid_rej = _seed_candidate(
            db, source_id=sid, text_path=a2,
            url="https://example.gov.kh/2",
        )

    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()),                # cand_pass Pass 1
        json.dumps(_p2_ok()),                  # cand_pass Pass 2
        json.dumps(_p1_reject_not_adopted()),  # cand_rej  Pass 1
    ])
    rc = runner.run(["--provider", "deepseek", "--limit", "2"])
    assert rc == 0

    with Database(db_path) as db:
        row_pass = db.get("classifications", {"candidate_id": cid_pass})
        row_rej = db.get("classifications", {"candidate_id": cid_rej})

    assert row_pass is not None
    assert row_pass["pass2_json"] is not None

    assert row_rej is not None
    assert row_rej["pass2_json"] is None


# ---------------------------------------------------------------------------
# 6. Candidates move to stage 'classified' (passed and rejected both)
# ---------------------------------------------------------------------------

def test_candidates_move_to_classified(tmp_path, monkeypatch):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    a1 = _write_article(tmp_path, "a1.txt")
    a2 = _write_article(tmp_path, "a2.txt")
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid_pass = _seed_candidate(
            db, source_id=sid, text_path=a1,
            url="https://example.gov.kh/1",
        )
        cid_rej = _seed_candidate(
            db, source_id=sid, text_path=a2,
            url="https://example.gov.kh/2",
        )

    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()),
        json.dumps(_p2_ok()),
        json.dumps(_p1_reject_not_adopted()),
    ])
    rc = runner.run(["--provider", "deepseek", "--limit", "2"])
    assert rc == 0

    with Database(db_path) as db:
        st_pass = db.get(
            "candidates", {"candidate_id": cid_pass}
        )["stage"]
        st_rej = db.get(
            "candidates", {"candidate_id": cid_rej}
        )["stage"]

    assert st_pass == "classified"
    assert st_rej == "classified"


# ---------------------------------------------------------------------------
# 7. Missing text file is an error and not written
# ---------------------------------------------------------------------------

def test_missing_text_file_is_error_and_not_written(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    missing = tmp_path / "does_not_exist.txt"
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=missing)

    # Provider must NOT be called.
    _patch_provider(monkeypatch, [])

    rc = runner.run(
        ["--candidate-id", str(cid), "--provider", "deepseek"]
    )
    assert rc == 0

    out = capsys.readouterr().out
    # New behaviour: missing text is its own skip category, not an error.
    assert "Skipped (no stored text): 1" in out
    assert "Processed: 0" in out
    # No classification row must be written.
    with Database(db_path) as db:
        assert db.get("classifications", {"candidate_id": cid}) is None


# ---------------------------------------------------------------------------
# 8. Cost cap stops the run cleanly with earlier work saved
# ---------------------------------------------------------------------------

def test_cost_cap_stops_run_cleanly_with_earlier_work_saved(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    a1 = _write_article(tmp_path, "a1.txt")
    a2 = _write_article(tmp_path, "a2.txt")
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid1 = _seed_candidate(
            db, source_id=sid, text_path=a1,
            url="https://example.gov.kh/1",
        )
        cid2 = _seed_candidate(
            db, source_id=sid, text_path=a2,
            url="https://example.gov.kh/2",
        )

    # Allow cand1 Pass 1 + Pass 2, then raise on cand2's Pass 1.
    _patch_stopping_provider(
        monkeypatch,
        responses=[
            json.dumps(_p1_pass()),
            json.dumps(_p2_ok()),
        ],
        stop_after=2,
    )

    rc = runner.run(["--provider", "deepseek", "--limit", "2"])
    assert rc == 1

    out = capsys.readouterr().out
    assert "STOPPED: cost cap reached" in out

    with Database(db_path) as db:
        row1 = db.get("classifications", {"candidate_id": cid1})
        row2 = db.get("classifications", {"candidate_id": cid2})
        st1 = db.get(
            "candidates", {"candidate_id": cid1}
        )["stage"]
        st2 = db.get(
            "candidates", {"candidate_id": cid2}
        )["stage"]

    # Earlier work is saved.
    assert row1 is not None
    assert st1 == "classified"
    # Work after the cap was not written.
    assert row2 is None
    assert st2 == "fetched"


# ---------------------------------------------------------------------------
# 9. One model and one prompt_version recorded for all rows in a run
# ---------------------------------------------------------------------------

def test_one_model_and_prompt_version_recorded(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    a1 = _write_article(tmp_path, "a1.txt")
    a2 = _write_article(tmp_path, "a2.txt")
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid1 = _seed_candidate(
            db, source_id=sid, text_path=a1,
            url="https://example.gov.kh/1",
        )
        cid2 = _seed_candidate(
            db, source_id=sid, text_path=a2,
            url="https://example.gov.kh/2",
        )

    _patch_provider(monkeypatch, [
        json.dumps(_p1_pass()), json.dumps(_p2_ok()),
        json.dumps(_p1_pass()), json.dumps(_p2_ok()),
    ])
    rc = runner.run(["--provider", "deepseek", "--limit", "2"])
    assert rc == 0

    with Database(db_path) as db:
        rows = db.query(
            "SELECT candidate_id, model, prompt_version "
            "FROM classifications ORDER BY candidate_id"
        )

    assert len(rows) == 2
    assert rows[0]["model"] == rows[1]["model"]
    assert rows[0]["prompt_version"] == rows[1]["prompt_version"]
    expected = json.dumps(
        {"pass1": "pass1_v3", "pass2": "pass2_v2"}, sort_keys=True
    )
    assert rows[0]["prompt_version"] == expected
    assert rows[0]["model"] not in (None, "", "unknown")