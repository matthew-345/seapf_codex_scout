"""Offline tests for app/helpers.py. No network, no real DB, no Streamlit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import helpers  # noqa: E402
from scout.db import Database, init_db  # noqa: E402


@pytest.fixture
def db_path(tmp_path):
    p = tmp_path / "test.db"
    init_db(p)
    with Database(db_path=str(p)) as db:
        yield db


def _add_event(db, event_id, **kw):
    values = {
        "event_id": event_id,
        "status": "pending",
        "policy_title": "A policy",
        "country": "Indonesia",
        "editorial_pillar": "Economics",
        "confidence": "High",
    }
    values.update(kw)
    db.insert("events", values)
    return event_id


def _add_source_and_candidate(db):
    db.insert("sources", {
        "source_id": 1, "name": "Official Gazette", "tier": "1",
        "url": "https://gov.example",
    })
    db.insert("candidates", {
        "candidate_id": 1, "source_id": 1,
        "url": "https://gov.example/a", "text_path": "/tmp/text.txt",
    })
    db.insert("classifications", {
        "candidate_id": 1,
        "pass1_json": json.dumps({"raw_json": {"rationale": "Because reasons"}}),
    })


# ---- vocabularies -------------------------------------------------------

def test_vocab_options_match_schema():
    schema = yaml.safe_load(
        (ROOT / "config" / "schema.yaml").read_text(encoding="utf-8")
    )
    vocabs = schema["vocabularies"]
    opts = helpers.load_vocab_options()

    assert set(opts) == {
        "country", "region", "editorial_pillar",
        "domain", "instrument_type", "affected_sector",
    }
    assert opts["country"] == vocabs["countries"]
    assert opts["region"] == vocabs["regions"]
    assert opts["editorial_pillar"] == vocabs["pillars"]
    assert opts["domain"] == vocabs["domains"]
    assert opts["instrument_type"] == vocabs["instrument_types"]
    assert opts["affected_sector"] == vocabs["affected_sectors"]
    assert "Defence / Security Pact" in opts["instrument_type"]


# ---- queue --------------------------------------------------------------

def test_queue_sorts_low_confidence_first(db_path):
    db = db_path
    _add_event(db, 1, confidence="High")
    _add_event(db, 2, confidence="Low")
    _add_event(db, 3, confidence="Medium")
    _add_event(db, 4, confidence="Low")

    ids = [r["event_id"] for r in helpers.list_events_for_queue(db)]
    assert ids == [2, 4, 1, 3]


def test_queue_filters_by_status(db_path):
    db = db_path
    _add_event(db, 1, status="pending")
    _add_event(db, 2, status="needs_official_source")
    _add_event(db, 3, status="approved")

    ids = [
        r["event_id"]
        for r in helpers.list_events_for_queue(db, {"status": "pending"})
    ]
    assert ids == [1]

    ids = [
        r["event_id"]
        for r in helpers.list_events_for_queue(
            db, {"status": ["pending", "needs_official_source"]}
        )
    ]
    assert ids == [1, 2]


def test_queue_filters_by_country(db_path):
    db = db_path
    _add_event(db, 1, country="Indonesia")
    _add_event(db, 2, country="Vietnam")

    ids = [
        r["event_id"]
        for r in helpers.list_events_for_queue(db, {"country": "Vietnam"})
    ]
    assert ids == [2]


def test_default_queue_excludes_approved_rejected_exported(db_path):
    db = db_path
    _add_event(db, 1, status="pending")
    _add_event(db, 2, status="needs_official_source")
    _add_event(db, 3, status="approved")
    _add_event(db, 4, status="rejected")
    _add_event(db, 5, status="exported")

    ids = [r["event_id"] for r in helpers.list_events_for_queue(db)]
    assert ids == [1, 2]


# ---- date check ---------------------------------------------------------

def test_date_check_accepts_blank():
    assert helpers.check_date_input("") == (True, "")
    assert helpers.check_date_input(None) == (True, "")


def test_date_check_accepts_valid_date():
    assert helpers.check_date_input("2026-01-01") == (True, "")


@pytest.mark.parametrize("bad", ["2026-13-01", "26-01-01", "not a date"])
def test_date_check_rejects_invalid(bad):
    ok, msg = helpers.check_date_input(bad)
    assert ok is False
    assert msg


# ---- detail -------------------------------------------------------------

def test_event_detail_returns_evidence_flags_and_blocked_state(db_path):
    db = db_path
    _add_source_and_candidate(db)
    _add_event(
        db, 1,
        candidate_id=1,
        official_source_url="https://facebook.com/post",
        adoption_date="2020-01-01",
        implementation_date="2020-01-01",
        adoption_evidence="The cabinet approved the plan.",
        original_language_title="Judul asli",
    )

    detail = helpers.get_event_detail(db, 1)
    assert detail is not None
    assert detail["validation"]["blocked"] is True
    assert detail["validation"]["hard_failures"]
    assert all(
        isinstance(f, dict) and f.get("code")
        for f in detail["validation"]["hard_failures"]
    )
    assert "confidence" in detail["validation"]
    assert detail["adoption_evidence"] == "The cabinet approved the plan."
    assert detail["original_language_title"] == "Judul asli"
    assert detail["source_name"] == "Official Gazette"
    assert detail["source_tier"] == "1"
    assert detail["pass1_rationale"] == "Because reasons"
    assert detail["text_path"] == "/tmp/text.txt"
    assert helpers.get_event_detail(db, 999) is None


def test_event_detail_does_not_write(db_path):
    db = db_path
    _add_source_and_candidate(db)
    _add_event(
        db, 1,
        candidate_id=1,
        official_source_url="https://facebook.com/post",
        adoption_date="2020-01-01",
    )

    events_before = [dict(r) for r in db.query(
        "SELECT * FROM events ORDER BY event_id"
    )]
    audit_before = [dict(r) for r in db.query(
        "SELECT * FROM audit_log ORDER BY id"
    )]

    helpers.get_event_detail(db, 1)

    assert [dict(r) for r in db.query(
        "SELECT * FROM events ORDER BY event_id"
    )] == events_before
    assert [dict(r) for r in db.query(
        "SELECT * FROM audit_log ORDER BY id"
    )] == audit_before