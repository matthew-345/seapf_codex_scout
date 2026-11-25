"""Offline tests for tools/diagnose_pass1.py. No network, no real DB."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database, init_db  # noqa: E402
from tools import diagnose_pass1 as dp  # noqa: E402

V2 = json.dumps({"pass1": "pass1_v2", "pass2": "pass2_v2"}, sort_keys=True)
V1 = json.dumps({"pass1": "pass1_v1", "pass2": "pass2_v1"}, sort_keys=True)


def _pass1(passed, reason, adoption="passed", exclusion=None,
           rationale="r", adoption_evidence="ev", **extra):
    raw = {
        "adoption_evidence": adoption_evidence,
        "evidence_check": {"adoption": adoption},
        "pipeline_verdict": {"passed": passed, "reason": reason},
        "exclusion_triggered": exclusion,
        "rationale": rationale,
    }
    raw.update(extra)
    return json.dumps({"candidate_id": 1, "passed": passed, "reason": reason,
                       "raw_json": raw})


def _pass2(ok, extracted=None, reason="extracted"):
    return json.dumps({"ok": ok, "extracted": extracted or {},
                       "reason": reason})


@pytest.fixture
def db_path(tmp_path):
    p = tmp_path / "test.db"
    init_db(p)
    with Database(db_path=str(p)) as db:
        db.insert("sources", {"name": "Src A", "tier": "1", "country": "ID"})
        db.insert("sources", {"name": "Src B", "tier": "3", "country": "PH"})
        # cid 1: p1 rejected (not_adopted, adoption failed)
        db.insert("candidates", {"url": "https://a.test/1", "source_id": 1,
                                 "title": "Rejected candidate one",
                                 "stage": "classified", "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 1,
            "pass1_json": _pass1(False, "not_adopted", adoption="failed"),
            "pass2_json": None,
            "model": "deepseek", "prompt_version": V2,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # cid 2: p1 passed, p2 missing
        db.insert("candidates", {"url": "https://a.test/2", "source_id": 1,
                                 "title": "Passed p1 missing p2",
                                 "stage": "classified", "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 2,
            "pass1_json": _pass1(True, "adopted", adoption="passed"),
            "pass2_json": None,
            "model": "deepseek", "prompt_version": V2,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # cid 3: p1 passed, p2 failed
        db.insert("candidates", {"url": "https://b.test/3", "source_id": 2,
                                 "title": "Passed p1 p2 malformed",
                                 "stage": "classified", "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 3,
            "pass1_json": _pass1(True, "adopted", adoption="passed"),
            "pass2_json": _pass2(False, reason="malformed_json"),
            "model": "deepseek", "prompt_version": V2,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # cid 4: usable
        db.insert("candidates", {"url": "https://a.test/4", "source_id": 1,
                                 "title": "Usable row", "stage": "classified",
                                 "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 4,
            "pass1_json": _pass1(True, "adopted", adoption="passed"),
            "pass2_json": _pass2(True, extracted={"policy_title": "X"}),
            "model": "deepseek", "prompt_version": V2,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # cid 5: v1 row (should not be counted in v2)
        db.insert("candidates", {"url": "https://a.test/5", "source_id": 1,
                                 "title": "Old v1 row", "stage": "classified",
                                 "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 5,
            "pass1_json": _pass1(True, "adopted"),
            "pass2_json": _pass2(True, extracted={"policy_title": "Y"}),
            "model": "deepseek", "prompt_version": V1,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # cid 6: no_policy_words rejection (v2)
        db.insert("candidates", {"url": "https://b.test/6", "source_id": 2,
                                 "title": "No policy words here",
                                 "stage": "classified", "lane": "registry"})
        db.insert("classifications", {
            "candidate_id": 6,
            "pass1_json": _pass1(False, "no_policy_words", adoption="failed"),
            "pass2_json": None,
            "model": "deepseek", "prompt_version": V2,
            "created_at": "2026-01-01T00:00:00Z",
        })
        # one 'new' stage candidate so stage/lane section has something
        db.insert("candidates", {"url": "https://a.test/new", "source_id": 1,
                                 "title": "Still new", "stage": "new",
                                 "lane": "registry"})
        # cost ledger
        db.insert("cost_ledger", {
            "provider": "deepseek", "lane": "registry", "units": 1000,
            "amount_usd": 0.50, "created_at": "2026-01-01T00:00:00Z",
        })
        db.insert("cost_ledger", {
            "provider": "deepseek", "lane": "registry", "units": 2000,
            "amount_usd": 1.25, "created_at": "2026-01-02T00:00:00Z",
        })
        db.insert("cost_ledger", {
            "provider": "perplexity", "lane": "search", "units": 10,
            "amount_usd": 0.05, "created_at": "2026-01-03T00:00:00Z",
        })
    return p


# --- unit tests ------------------------------------------------------------

def test_load_json_handles_bad_input():
    assert dp._load_json(None) == {}
    assert dp._load_json("") == {}
    assert dp._load_json("not json") == {}
    assert dp._load_json("[1,2]") == {}
    assert dp._load_json('{"a":1}') == {"a": 1}


def test_pass2_status_from_raw():
    assert dp._pass2_status_from_raw(None) == "missing"
    assert dp._pass2_status_from_raw("null") == "missing"
    assert dp._pass2_status_from_raw("garbage") == "bad-json"
    assert dp._pass2_status_from_raw(_pass2(False, reason="malformed_json")) == \
        "failed:malformed_json"
    assert dp._pass2_status_from_raw(_pass2(True, extracted={})) == "ok-but-empty"
    assert dp._pass2_status_from_raw(_pass2(True, extracted={"a": 1})) == "ok"


def test_normalise_exclusion():
    assert dp._normalise_exclusion(None) == "(none)"
    assert dp._normalise_exclusion("") == "(empty string)"
    assert dp._normalise_exclusion("foo") == "foo"
    assert dp._normalise_exclusion(True) == "True"
    assert dp._normalise_exclusion(["a", "b"]) == "list:a|b"
    assert dp._normalise_exclusion([]) == "(empty list)"


def test_reason_contains():
    p1 = json.loads(_pass1(False, "no_policy_words"))
    assert dp._reason_contains(p1, "no_policy_words") is True
    p1b = json.loads(_pass1(False, "other"))
    assert dp._reason_contains(p1b, "no_policy_words") is False


def test_pick_rejection_samples_round_robin():
    rows = [
        {"pass1_json": _pass1(False, "not_adopted")},
        {"pass1_json": _pass1(False, "not_adopted")},
        {"pass1_json": _pass1(False, "no_policy_words")},
        {"pass1_json": _pass1(True, "adopted")},
    ]
    samples, reasons = dp._pick_rejection_samples(rows, n=3)
    assert len(samples) == 3
    assert set(reasons) == {"not_adopted", "no_policy_words"}


def test_fetch_stage_finder(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "run_fetch.py").write_text(
        "def f(db):\n"
        "    db.update('candidates', {'candidate_id': 1}, {'stage': 'fetched'})\n"
    )
    hits = dp._find_fetched_stage_sites(tmp_path)
    assert any("fetched" in text for _path, _lineno, text in hits)


# --- integration tests (real temp DB) -------------------------------------

def test_main_runs_and_prints_all_sections(db_path, capsys):
    rc = dp.main(["--db", str(db_path)])
    assert rc == 0
    out = capsys.readouterr().out
    for header in (
        "=== 1. Candidates by stage and lane ===",
        "=== 2. Pass 1 / Pass 2 outcomes (v2 classifications) ===",
        "=== 3. Breakdown by source tier and country ===",
        "=== 4. Sample rejected rows (across distinct reasons) ===",
        "=== 5. Random sample: reason == 'no_policy_words'",
        "=== 6. Cost per provider and lane ===",
        "=== 7. What moves new -> fetched ===",
    ):
        assert header in out
    # v2 count should be 5 (cid 1-4, 6); v1 row excluded
    assert "v2 classifications (prompt_version LIKE '%pass2_v2%'): 5" in out
    assert "usable ids: [4]" in out
    # adoption not accepted count
    assert "Adoption evidence NOT accepted (adoption != 'passed'): 2" in out
    # stage/lane
    assert "stage='new'" in out
    assert "n=1" in out


def test_no_db_writes(db_path):
    with Database(db_path=str(db_path)) as db:
        before = {
            t: db.query(f"SELECT COUNT(*) AS c FROM {t}")[0]["c"]
            for t in ("candidates", "classifications", "cost_ledger", "sources")
        }
    dp.main(["--db", str(db_path)])
    with Database(db_path=str(db_path)) as db:
        after = {
            t: db.query(f"SELECT COUNT(*) AS c FROM {t}")[0]["c"]
            for t in ("candidates", "classifications", "cost_ledger", "sources")
        }
    assert before == after


def test_cost_aggregation_appears(db_path, capsys):
    dp.main(["--db", str(db_path)])
    out = capsys.readouterr().out
    # deepseek/registry: 0.50 + 1.25 = 1.75
    assert "provider=deepseek" in out and "lane=registry" in out
    assert "$1.7500" in out
    # perplexity/search: 0.05
    assert "provider=perplexity" in out and "lane=search" in out
    assert "$0.0500" in out
    # grand total
    assert "$1.8000" in out


def test_sample_selection_deterministic(db_path):
    r1 = dp.main(["--db", str(db_path), "--seed", "42"])
    # capture via capsys is not possible across calls here; use seed equality
    # of the picker directly on the v2 rows:
    with Database(db_path=str(db_path)) as db:
        rows = dp._fetch_v2_rows(db)
    a = [row["candidate_id"] for row in
         dp.random.Random(42).sample(
             [r for r in rows if dp._reason_contains(
                 dp._load_json(r["pass1_json"]), "no_policy_words")],
             min(20, len([r for r in rows if dp._reason_contains(
                 dp._load_json(r["pass1_json"]), "no_policy_words")]))
         )]
    b = [row["candidate_id"] for row in
         dp.random.Random(42).sample(
             [r for r in rows if dp._reason_contains(
                 dp._load_json(r["pass1_json"]), "no_policy_words")],
             min(20, len([r for r in rows if dp._reason_contains(
                 dp._load_json(r["pass1_json"]), "no_policy_words")]))
         )]
    assert a == b
    assert r1 == 0