"""Offline tests for scout/events.py. No network, no real DB."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database, init_db  # noqa: E402
from scout import events  # noqa: E402

V2 = json.dumps({"pass1": "pass1_v2", "pass2": "pass2_v2"}, sort_keys=True)


def _vocab():
    with open(ROOT / "config" / "schema.yaml", "r", encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("vocabularies") or {}


def _valid_extracted(vocab):
    return {
        "policy_title": "Policy One Two",
        "short_title": "Short One",
        "country": vocab["countries"][0],
        "region": vocab["regions"][0],
        "organization": "Org X",
        "editorial_pillar": vocab["pillars"][0],
        "domain": vocab["domains"][0],
        "instrument_type": vocab["instrument_types"][0],
        "instrument_type_confidence": "High",
        "affected_sectors": [vocab["affected_sectors"][0]],
        "adoption_date": "2026-03-01",
        "implementation_date": "",
        "executive_summary": "First sentence. Second sentence. Third sentence.",
        "keywords": ["a", "b", "c"],
        "pillar_reason": "because",
        "confidence": "High",
    }


def _valid_pass1(evidence="Evidence text", passed=True, evidence_check="passed"):
    raw = {
        "adoption_evidence": evidence,
        "evidence_check": {"adoption": evidence_check},
        "pipeline_verdict": {"passed": passed, "reason": "ok"},
    }
    return json.dumps({"candidate_id": 1, "passed": passed, "raw_json": raw})


def _valid_pass2(extracted, ok=True, impl_basis=""):
    raw = {"implementation_basis": impl_basis}
    return json.dumps({"ok": ok, "extracted": extracted, "raw_json": raw})


def _seed(db, extracted=None, pass1=None, pass2=None,
          candidate_kwargs=None, classification_kwargs=None):
    vocab = _vocab()
    ext = extracted if extracted is not None else _valid_extracted(vocab)
    p1 = pass1 if pass1 is not None else _valid_pass1()
    p2 = pass2 if pass2 is not None else _valid_pass2(ext)
    cand = {
        "url": "https://gov.test/p/1",
        "canonical_url": "https://gov.test/p/1",
        "source_id": 1,
        "title": "Title",
        "stage": "classified",
        "lane": "registry",
        "language": "en",
    }
    if candidate_kwargs:
        cand.update(candidate_kwargs)
    cid = db.insert("candidates", cand)
    cl = {
        "candidate_id": cid,
        "pass1_json": p1,
        "pass2_json": p2,
        "model": "deepseek",
        "prompt_version": V2,
        "created_at": "2026-01-01T00:00:00Z",
    }
    if classification_kwargs:
        cl.update(classification_kwargs)
    db.insert("classifications", cl)
    return cid


@pytest.fixture
def db_path(tmp_path):
    p = tmp_path / "test.db"
    init_db(p)
    with Database(db_path=str(p)) as db:
        db.insert("sources", {
            "name": "Official Test",
            "tier": "1",
            "country": "ID",
            "official_domain": "gov.test",
            "url": "https://gov.test/",
            "language": "en",
            "state_controlled": 0,
        })
    return p


def _open(db_path):
    return Database(db_path=str(db_path))


# ---- create -------------------------------------------------------------

def test_create_one_event_from_valid_classification(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        result = events.create_events_from_classifications(db)
        assert result["created"] == 1
        assert result["already_existed"] == 0
        row = db.get("events", {"candidate_id": cid})
        assert row is not None
        assert row["status"] in ("pending", "needs_official_source")


def test_create_no_duplicate_on_rerun(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        result = events.create_events_from_classifications(db)
        assert result["created"] == 0
        assert result["already_existed"] == 1
        rows = db.query(
            "SELECT * FROM events WHERE candidate_id = ?", [cid]
        )
        assert len(rows) == 1


def test_create_skips_rejected_pass1(db_path):
    with _open(db_path) as db:
        cid = _seed(db, pass1=_valid_pass1(passed=False))
        result = events.create_events_from_classifications(db)
        assert result["created"] == 0
        assert db.get("events", {"candidate_id": cid}) is None


def test_create_skips_failed_pass2(db_path):
    with _open(db_path) as db:
        ext = _valid_extracted(_vocab())
        cid = _seed(db, extracted=ext, pass2=_valid_pass2(ext, ok=False))
        result = events.create_events_from_classifications(db)
        assert result["created"] == 0
        assert db.get("events", {"candidate_id": cid}) is None


def test_create_skips_empty_extracted(db_path):
    with _open(db_path) as db:
        cid = _seed(db, extracted={}, pass2=_valid_pass2({}))
        result = events.create_events_from_classifications(db)
        assert result["created"] == 0
        assert db.get("events", {"candidate_id": cid}) is None


def test_blank_adoption_date_created_but_approve_raises(db_path):
    with _open(db_path) as db:
        ext = _valid_extracted(_vocab())
        ext["adoption_date"] = ""
        ext["implementation_date"] = ""
        cid = _seed(db, extracted=ext)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        assert row is not None
        with pytest.raises(ValueError):
            events.approve_event(db, row["event_id"])


def test_status_needs_official_source_when_only_H2_official_source_url(db_path):
    with _open(db_path) as db:
        cid = _seed(db, candidate_kwargs={"url": "", "canonical_url": ""})
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        assert row is not None
        assert row["status"] == "needs_official_source"


def test_status_pending_when_other_hard_failure(db_path):
    with _open(db_path) as db:
        cid = _seed(db, pass1=_valid_pass1(evidence=""))
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        assert row is not None
        assert row["status"] == "pending"


def test_create_stores_implementation_basis_and_adoption_evidence_verified(db_path):
    with _open(db_path) as db:
        ext = _valid_extracted(_vocab())
        ext["implementation_date"] = "2026-06-01"
        p2 = _valid_pass2(ext, impl_basis="stated_date")
        cid = _seed(db, extracted=ext, pass2=p2)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        assert row["implementation_basis"] == "stated_date"
        assert row["adoption_evidence_verified"] == 1


def test_create_stores_corroborated_and_override_reason(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        assert row["corroborated"] == 0
        assert row["override_reason"] == ""


# ---- update -------------------------------------------------------------

def test_update_event_fields_writes_audit_log_with_old_and_new(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        eid = row["event_id"]
        events.update_event_fields(
            db, eid, {"policy_title": "Different Title"}, "tester",
        )
        logs = db.query(
            "SELECT * FROM audit_log WHERE event_id = ? ORDER BY id", [eid]
        )
        matching = [l for l in logs if l["field"] == "policy_title"]
        assert len(matching) == 1
        assert matching[0]["old_value"] == "Policy One Two"
        assert matching[0]["new_value"] == "Different Title"
        assert matching[0]["changed_by"] == "tester"


def test_update_event_fields_fixes_H1_clears_failure(db_path):
    vocab = _vocab()
    with _open(db_path) as db:
        ext = _valid_extracted(vocab)
        ext["country"] = "Narnia"
        cid = _seed(db, extracted=ext)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        flags = json.loads(row["validation_flags"])
        assert any(
            f["code"] == "H1" and f["field"] == "country"
            for f in flags["hard_failures"]
        )
        events.update_event_fields(
            db, row["event_id"],
            {"country": vocab["countries"][0]}, "tester",
        )
        row2 = db.get("events", {"candidate_id": cid})
        flags2 = json.loads(row2["validation_flags"])
        assert not any(
            f["code"] == "H1" and f["field"] == "country"
            for f in flags2["hard_failures"]
        )


def test_update_event_fields_refuses_invalid_vocab(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        eid = row["event_id"]
        with pytest.raises(ValueError):
            events.update_event_fields(
                db, eid, {"country": "Narnia"}, "tester",
            )
        row2 = db.get("events", {"event_id": eid})
        assert row2["country"] == row["country"]
        logs = db.query(
            "SELECT * FROM audit_log WHERE event_id = ?", [eid]
        )
        assert not any(l["field"] == "country" for l in logs)


# ---- reject -------------------------------------------------------------

def test_reject_event_keeps_row_and_stores_reason(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        eid = row["event_id"]
        events.reject_event(db, eid, "not_adopted", "because")
        row2 = db.get("events", {"event_id": eid})
        assert row2 is not None
        assert row2["status"] == "rejected"
        assert row2["rejection_reason"] == "not_adopted"
        assert row2["reviewer_notes"] == "because"


def test_reject_event_unknown_reason_refused(db_path):
    with _open(db_path) as db:
        cid = _seed(db)
        events.create_events_from_classifications(db)
        row = db.get("events", {"candidate_id": cid})
        eid = row["event_id"]
        with pytest.raises(ValueError):
            events.reject_event(db, eid, "bogus", "x")
        row2 = db.get("events", {"event_id": eid})
        assert row2["status"] == row["status"]