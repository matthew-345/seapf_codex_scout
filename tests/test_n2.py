"""N2 tests: evidence, v2 prompts, model name, pricing, dry-run, reclassify."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout.config import get_llm_config, get_prompts, get_settings
from scout.db import Database
from scout.evidence import evidence_in_text, normalize_for_match
from scout.llm import get_provider, LLMNotConfigured

import tools.run_classify as runner

# Reuse helpers from test_run_classify so we stay aligned.
from tests.test_run_classify import (
    ARTICLE_TEXT, EVIDENCE,
    _p1_pass, _p2_ok,
    _seed_source, _seed_candidate, _write_article,
    _redirect_database, _patch_provider,
)


def _p2_ok_v2(**overrides):
    """v2 payload. Uses the same keys as _p2_ok (which now includes v2 keys)."""
    return _p2_ok(**overrides)


# ---------------------------------------------------------------------------
# N2-C: evidence_in_text
# ---------------------------------------------------------------------------

def test_normalize_nfc_and_quotes():
    s = "don\u2019t \u201Cquote\u201D \u2013 me\u00A0please"
    n = normalize_for_match(s)
    assert "'" in n
    assert '"' in n
    assert "-" in n
    assert "don't" in n


def test_evidence_exact_match():
    assert evidence_in_text(EVIDENCE, ARTICLE_TEXT) is True


def test_evidence_whitespace_difference():
    spaced = "The National Assembly\nadopted  Law 123 on 3 March 2026."
    assert evidence_in_text(spaced, ARTICLE_TEXT) is True


def test_evidence_curly_vs_straight_quotes():
    text = 'The president said "We adopt this."'
    evidence = "The president said \u201CWe adopt this.\u201D"
    assert evidence_in_text(evidence, text) is True


def test_evidence_different_case_fails():
    assert evidence_in_text(EVIDENCE.lower(), ARTICLE_TEXT) is False


def test_evidence_ellipsis_fails():
    e1 = "The National Assembly ... Law 123."
    e2 = "The National Assembly \u2026 Law 123."
    assert evidence_in_text(e1, ARTICLE_TEXT) is False
    assert evidence_in_text(e2, ARTICLE_TEXT) is False


def test_evidence_empty_fails():
    assert evidence_in_text("", ARTICLE_TEXT) is False
    assert evidence_in_text("   ", ARTICLE_TEXT) is False


def test_evidence_too_short_fails():
    assert evidence_in_text("Law 123", ARTICLE_TEXT) is False


def test_evidence_paraphrase_fails():
    assert evidence_in_text(
        "The National Assembly voted into law Law 123.", ARTICLE_TEXT
    ) is False


def test_evidence_beyond_truncation_fails():
    # Put the evidence at the very end; truncate well before it.
    text = ("padding " * 500) + EVIDENCE
    truncated = text[:200]
    assert evidence_in_text(EVIDENCE, truncated) is False


# ---------------------------------------------------------------------------
# N2-A / N2-B: v2 prompt files
# ---------------------------------------------------------------------------

def test_pass1_v2_loads():
    p = get_prompts("pass1_v2")
    assert p["version"] == "pass1_v2"
    assert "{adoption_test}" in p["system"]
    assert "personnel_action" in p["system"]
    assert "sub_national" in p["system"]
    assert "index_page" in p["system"]
    assert "bundle" in p["system"]
    assert "{article_text}" in p["user"]


def test_pass2_v2_loads():
    p = get_prompts("pass2_v2")
    assert p["version"] == "pass2_v2"
    for key in (
        "adoption_date_evidence",
        "implementation_basis",
        "implementation_date_evidence",
    ):
        assert key in p["system"]
    assert "stated_date" in p["system"]
    assert "immediate" in p["system"]
    assert "not_stated" in p["system"]


def test_v1_prompts_unchanged():
    p1 = get_prompts("pass1_v1")
    p2 = get_prompts("pass2_v1")
    assert p1["version"] == "pass1_v1"
    assert p2["version"] == "pass2_v1"
    # v1 does NOT mention v2-only exclusions
    assert "personnel_action" not in p1["system"]


# ---------------------------------------------------------------------------
# N2-D: config/llm.yaml has pricing block; model name not from env
# ---------------------------------------------------------------------------

def test_llm_yaml_has_pricing_block():
    cfg = get_llm_config()
    pricing = cfg.get("pricing")
    assert isinstance(pricing, dict)
    assert "verified" in pricing
    assert "input_per_million_usd" in pricing
    assert "output_per_million_usd" in pricing


def test_llm_yaml_has_cost_cap_and_max_input():
    cfg = get_llm_config()
    assert cfg.get("cost_cap_usd") == 0.60
    assert cfg.get("max_input_chars") == 12000


def test_model_name_ignored_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "some-other-model")
    assert get_settings()["model_name"] is None


def test_real_run_refuses_when_pricing_unverified(monkeypatch):
    monkeypatch.setenv("ALLOW_REAL_LLM", "1")
    cfg = get_llm_config()
    if cfg.get("pricing", {}).get("verified"):
        pytest.skip("pricing verified; refusal not testable here")
    with pytest.raises(LLMNotConfigured, match="pricing"):
        get_provider("deepseek", settings={"deepseek_api_key": "fake"})


# ---------------------------------------------------------------------------
# N2-F: dry-run makes zero provider calls
# ---------------------------------------------------------------------------

def test_dry_run_no_provider_calls(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)

    provider = _patch_provider(monkeypatch, [])

    rc = runner.run(["--dry-run", "--candidate-id", str(cid)])
    assert rc == 0
    assert provider.calls() == []

    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "Would classify" in out
    assert "Cost cap" in out


# ---------------------------------------------------------------------------
# N2-F: default run skips already-classified candidates
# ---------------------------------------------------------------------------

def test_default_skips_already_classified(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)
        # Seed a v2 classification (current prompt_version)
        current_version = runner._prompt_version_json()
        db.insert("classifications", {
            "candidate_id": cid,
            "pass1_json": "{}",
            "pass2_json": None,
            "model": "deepseek-chat",
            "prompt_version": current_version,
            "created_at": "2026-01-01T00:00:00Z",
        })

    provider = _patch_provider(monkeypatch, [])
    rc = runner.run(["--candidate-id", str(cid), "--provider", "deepseek"])
    assert rc == 0
    assert provider.calls() == []
    out = capsys.readouterr().out
    assert "Skipped (same prompt_version): 1" in out


# ---------------------------------------------------------------------------
# N2-F: --reclassify requires YES unless --yes
# ---------------------------------------------------------------------------

def test_reclassify_requires_confirmation(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "codex.db"
    _redirect_database(monkeypatch, db_path)

    article = _write_article(tmp_path)
    stale = json.dumps({"pass1": "pass1_v0", "pass2": "pass2_v0"},
                      sort_keys=True)
    with Database(db_path) as db:
        sid = _seed_source(db)
        cid = _seed_candidate(db, source_id=sid, text_path=article)
        db.insert("classifications", {
            "candidate_id": cid, "pass1_json": "{}", "pass2_json": None,
            "model": "old", "prompt_version": stale,
            "created_at": "2026-01-01T00:00:00Z",
        })

    provider = _patch_provider(monkeypatch, [])
    monkeypatch.setattr("builtins.input", lambda prompt: "no")

    rc = runner.run([
        "--candidate-id", str(cid), "--provider", "deepseek", "--reclassify",
    ])
    assert rc == 0
    assert provider.calls() == []
    out = capsys.readouterr().out
    assert "Aborted." in out

    with Database(db_path) as db:
        archived = db.query(
            "SELECT COUNT(*) AS n FROM classifications_archive "
            "WHERE candidate_id = ?", [cid],
        )
        assert archived[0]["n"] == 0
        row = db.get("classifications", {"candidate_id": cid})
        assert row["prompt_version"] == stale  # unchanged


# ---------------------------------------------------------------------------
# Migration is additive and idempotent
# ---------------------------------------------------------------------------

def test_archive_migration_idempotent(tmp_path):
    db_path = tmp_path / "codex.db"
    with Database(db_path) as db:
        tables = {
            r[0] for r in db.query(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "classifications_archive" in tables
    # Opening again must not fail.
    with Database(db_path) as db:
        assert db.query("SELECT COUNT(*) AS n FROM classifications_archive")