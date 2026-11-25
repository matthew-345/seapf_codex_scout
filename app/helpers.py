"""Pure helper logic for the Codex Scout review app.

No streamlit, no sqlite3, no SQL, no network. Reads config files and calls
Database / scout.events read helpers only.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import yaml

from scout.events import validate_event

_ROOT = Path(__file__).resolve().parent.parent
_SCHEMA_PATH = _ROOT / "config" / "schema.yaml"
_VALIDATION_PATH = _ROOT / "config" / "validation.yaml"

# app key -> schema.yaml vocabulary key (values are returned exactly as written)
VOCAB_KEYS = {
    "country": "countries",
    "region": "regions",
    "editorial_pillar": "pillars",
    "domain": "domains",
    "instrument_type": "instrument_types",
    "affected_sector": "affected_sectors",
}

DEFAULT_QUEUE_STATUSES = ("pending", "needs_official_source")

RULE_CODES = tuple(f"H{i}" for i in range(1, 8)) + tuple(
    f"S{i}" for i in range(1, 8)
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_vocab_options() -> dict:
    """Vocabulary lists for the locked dropdowns, exactly as written."""
    vocabs = _read_yaml(_SCHEMA_PATH).get("vocabularies") or {}
    return {
        app_key: list(vocabs.get(yaml_key) or [])
        for app_key, yaml_key in VOCAB_KEYS.items()
    }


def check_date_input(value):
    """Return (ok, error_message). Blank is ok; otherwise real YYYY-MM-DD."""
    s = "" if value is None else str(value).strip()
    if not s:
        return True, ""
    if not _DATE_RE.match(s):
        return False, f"{s!r} is not in YYYY-MM-DD form"
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return False, f"{s!r} is not a real calendar date"
    return True, ""


def rule_labels() -> dict:
    """Plain labels for H1-H7 and S1-S7, read from config/validation.yaml."""
    rules = _read_yaml(_VALIDATION_PATH).get("rules") or {}
    return {
        code: str((rules.get(code) or {}).get("message") or "")
        for code in RULE_CODES
    }


def _parse_flags(raw) -> dict:
    empty = {"hard_failures": [], "soft_flags": []}
    if not raw:
        return empty
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return empty
    if not isinstance(data, dict):
        return empty
    return {
        "hard_failures": list(data.get("hard_failures") or []),
        "soft_flags": list(data.get("soft_flags") or []),
    }


def _codes(flags) -> list:
    return [
        str(f["code"])
        for f in flags
        if isinstance(f, dict) and f.get("code")
    ]


def _is_low(confidence) -> bool:
    return str(confidence or "").strip().lower() == "low"


def list_events_for_queue(db, filters=None) -> list:
    """Queue rows: Low confidence first, then by event_id."""
    filters = dict(filters or {})

    statuses = filters.get("status")
    if statuses is None:
        statuses = DEFAULT_QUEUE_STATUSES
    if isinstance(statuses, str):
        statuses = (statuses,)
    statuses = tuple(statuses)

    rows = []
    for row in db.list_events_with_source():
        if statuses and row.get("status") not in statuses:
            continue
        if filters.get("country") and row.get("country") != filters["country"]:
            continue
        if filters.get("pillar") and (
            row.get("editorial_pillar") != filters["pillar"]
        ):
            continue
        if filters.get("confidence") and (
            row.get("confidence") != filters["confidence"]
        ):
            continue
        if filters.get("source_tier") and (
            row.get("source_tier") != filters["source_tier"]
        ):
            continue
        row = dict(row)
        row["blocking_codes"] = _codes(
            _parse_flags(row.get("validation_flags"))["hard_failures"]
        )
        rows.append(row)

    rows.sort(key=lambda r: (
        0 if _is_low(r.get("confidence")) else 1,
        r.get("event_id") or 0,
    ))
    return rows


def _pass1_rationale(raw) -> str:
    if not raw:
        return ""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw_json = data.get("raw_json")
    if not isinstance(raw_json, dict):
        return ""
    return str(raw_json.get("rationale") or "")


def get_event_detail(db, event_id) -> dict | None:
    """Everything the Review page shows for one event. Writes nothing."""
    row = db.get("events", {"event_id": event_id})
    if row is None:
        return None
    event = dict(row)

    candidate = None
    if event.get("candidate_id") is not None:
        c = db.get("candidates", {"candidate_id": event["candidate_id"]})
        if c is not None:
            candidate = dict(c)

    source = None
    if candidate and candidate.get("source_id") is not None:
        s = db.get("sources", {"source_id": candidate["source_id"]})
        if s is not None:
            source = dict(s)

    rationale = ""
    if event.get("candidate_id") is not None:
        cls = db.get("classifications", {"candidate_id": event["candidate_id"]})
        if cls is not None:
            rationale = _pass1_rationale(dict(cls).get("pass1_json"))

    res = validate_event(db, event_id) or {}

    return {
        "event": event,
        "validation": {
            "hard_failures": list(res.get("hard_failures") or []),
            "soft_flags": list(res.get("soft_flags") or []),
            "confidence": res.get("confidence"),
            "blocked": bool(res.get("blocked")),
        },
        "source_url": event.get("official_source_url") or "",
        "source_name": (source or {}).get("name") or "",
        "source_tier": (source or {}).get("tier") or "",
        "adoption_evidence": event.get("adoption_evidence") or "",
        "original_language_title": event.get("original_language_title") or "",
        "pass1_rationale": rationale,
        "text_path": (candidate or {}).get("text_path") or "",
    }


def get_audit_log(db, event_id) -> list:
    return db.list_audit_log(event_id)