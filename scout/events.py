"""Event creation, editing, approval, rejection for Codex Scout.

No network, no LLM. DB access goes through scout.db.Database only.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from scout.validate import load_validation_config, validate_row
from scout.validate_adapter import row_from_classification
from scout.validation_context import build_context_from_sources


REJECTION_REASONS = (
    "not_adopted",
    "outside_date_window",
    "fails_criteria",
    "duplicate",
    "not_national",
    "other",
)

EVENT_STATUSES = (
    "pending",
    "needs_official_source",
    "approved",
    "rejected",
    "exported",
)

_EDITABLE_FIELDS = frozenset({
    "policy_title", "short_title", "country", "region", "organization",
    "editorial_pillar", "domain", "instrument_type", "affected_sectors",
    "adoption_date", "implementation_date", "executive_summary", "keywords",
    "official_source_url", "pillar_reason", "adoption_date_precision",
    "implementation_date_precision", "original_language_title",
    "instrument_type_confidence", "corroborated", "adoption_evidence",
    "implementation_basis", "adoption_evidence_verified", "override_reason",
    "reviewer_notes",
})

_CONTROLLED_FIELDS = frozenset({
    "country", "region", "editorial_pillar", "domain", "instrument_type",
    "affected_sectors",
})

_CONTROLLED_TO_VOCAB = {
    "country": "countries",
    "region": "regions",
    "editorial_pillar": "pillars",
    "domain": "domains",
    "instrument_type": "instrument_types",
}


# ---- small helpers -------------------------------------------------------

def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _s(v) -> str:
    if v is None:
        return ""
    return str(v)


def _join_list(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return ", ".join(
            str(x).strip() for x in v if x is not None and str(x).strip()
        )
    return str(v)


def _flags_json(res: dict) -> str:
    return json.dumps({
        "hard_failures": res.get("hard_failures") or [],
        "soft_flags": res.get("soft_flags") or [],
    })


def _pending_or_needs_official_source(res: dict) -> str:
    hf = res.get("hard_failures") or []
    if hf and all(
        f.get("code") == "H2" and f.get("field") == "official_source_url"
        for f in hf
    ):
        return "needs_official_source"
    return "pending"


def _derive_status_after_update(res: dict, current_status: str) -> str:
    if current_status == "approved":
        if res.get("blocked"):
            return _pending_or_needs_official_source(res)
        return "approved"
    return _pending_or_needs_official_source(res)


def _load_vocab() -> dict:
    schema_path = (
        Path(__file__).resolve().parent.parent / "config" / "schema.yaml"
    )
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = yaml.safe_load(f) or {}
    return schema.get("vocabularies") or {}


def _build_context(db):
    sources = db.list_sources_for_context()
    ctx, _stats = build_context_from_sources(sources)
    return ctx


def _values_equal(a, b) -> bool:
    if a in (None, "") and b in (None, ""):
        return True
    if a is None or b is None:
        return False
    return a == b


def _audit_str(v):
    if v is None:
        return None
    return str(v)


def _coerce_for_storage(field: str, value):
    if field in ("affected_sectors", "keywords"):
        return _join_list(value)
    if field in ("corroborated", "adoption_evidence_verified"):
        return 1 if value else 0
    return value


def _valid_controlled(field: str, value, vocab: dict) -> bool:
    if field == "affected_sectors":
        allowed = vocab.get("affected_sectors") or []
        if value is None or value == "":
            return True
        s = value if isinstance(value, str) else _join_list(value)
        if not s.strip():
            return True
        for part in [p.strip() for p in s.split(",") if p.strip()]:
            if part not in allowed:
                return False
        return True
    allowed = vocab.get(_CONTROLLED_TO_VOCAB[field]) or []
    if value is None or value == "":
        return True
    return value in allowed


def _pass1_passed(pass1) -> bool:
    if not isinstance(pass1, dict):
        return True
    rj = pass1.get("raw_json")
    if not isinstance(rj, dict):
        return True
    verdict = rj.get("pipeline_verdict")
    if not isinstance(verdict, dict):
        return True
    return verdict.get("passed") is not False


def _pass2_ok_and_nonempty(pass2):
    if not isinstance(pass2, dict):
        return False, "pass2_not_ok"
    if pass2.get("ok") is not True:
        return False, "pass2_not_ok"
    ext = pass2.get("extracted")
    if not isinstance(ext, dict) or not ext:
        return False, "pass2_empty_extracted"
    return True, ""

def _flag_bool(v) -> bool:
    """Coerce a stored 0/1 flag. Handles int, bool, '0'/'1',
    'true'/'false', None, and anything falsy."""
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v != 0
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "0", "false", "no", "f"):
            return False
        if s in ("1", "true", "yes", "t"):
            return True
        try:
            return int(s) != 0
        except ValueError:
            return bool(s)
    return bool(v)

def _event_to_validator_row(event: dict) -> dict:
    return {
        "policy_title": event.get("policy_title") or "",
        "short_title": event.get("short_title") or "",
        "country": event.get("country") or "",
        "region": event.get("region") or "",
        "organization": event.get("organization") or "",
        "pillar": event.get("editorial_pillar") or "",
        "domain": event.get("domain") or "",
        "instrument_type": event.get("instrument_type") or "",
        "instrument_type_confidence": event.get("instrument_type_confidence"),
        "affected_sectors": event.get("affected_sectors") or "",
        "adoption_date": event.get("adoption_date") or "",
        "implementation_date": event.get("implementation_date") or "",
        "executive_summary": event.get("executive_summary") or "",
        "keywords": event.get("keywords") or "",
        "pillar_reason": event.get("pillar_reason") or "",
        "confidence": event.get("confidence"),
        "implementation_basis": event.get("implementation_basis"),
        "adoption_evidence": event.get("adoption_evidence") or "",
        "adoption_evidence_verified": _flag_bool(
            event.get("adoption_evidence_verified")
        ),
        "official_source_url": event.get("official_source_url") or "",
        "override_reason": event.get("override_reason") or "",
        "corroborated": _flag_bool(event.get("corroborated")),
        "source_language": "",
        "source_tier": None,
        "state_controlled": False,
    }


def _revalidate(db, event: dict) -> dict:
    config = load_validation_config()
    ctx = _build_context(db)
    row = _event_to_validator_row(event)
    return validate_row(row, ctx, config=config)


# ---- create -------------------------------------------------------------

def create_events_from_classifications(db) -> dict:
    config = load_validation_config()
    field_map = config.get("field_map") or {}
    context = _build_context(db)

    created = 0
    already_existed = 0
    skipped: list[dict] = []
    now = _utcnow()

    for rec in db.list_validation_rows():
        candidate = rec.get("candidate") or {}
        cid = candidate.get("candidate_id")
        if cid is None:
            continue

        if not _pass1_passed(rec.get("pass1")):
            skipped.append({"candidate_id": cid, "reason": "pass1_failed"})
            continue

        ok, reason = _pass2_ok_and_nonempty(rec.get("pass2"))
        if not ok:
            skipped.append({"candidate_id": cid, "reason": reason})
            continue

        existing = db.get("events", {"candidate_id": cid})
        if existing is not None:
            already_existed += 1
            continue

        row = row_from_classification(
            candidate, rec.get("pass1"), rec.get("pass2"),
            rec.get("source"), field_map,
        )
        res = validate_row(row, context, config=config)
        status = _pending_or_needs_official_source(res)

        values = {
            "candidate_id": cid,
            "status": status,
            "policy_title": _s(row.get("policy_title")),
            "short_title": _s(row.get("short_title")),
            "country": _s(row.get("country")),
            "region": _s(row.get("region")),
            "organization": _s(row.get("organization")),
            "editorial_pillar": _s(row.get("pillar")),
            "domain": _s(row.get("domain")),
            "instrument_type": _s(row.get("instrument_type")),
            "instrument_type_confidence": _s(
                row.get("instrument_type_confidence")
            ),
            "affected_sectors": _join_list(row.get("affected_sectors")),
            "adoption_date": _s(row.get("adoption_date")),
            "implementation_date": _s(row.get("implementation_date")),
            "executive_summary": _s(row.get("executive_summary")),
            "keywords": _join_list(row.get("keywords")),
            "official_source_url": _s(row.get("official_source_url")),
            "pillar_reason": _s(row.get("pillar_reason")),
            "confidence": res.get("confidence"),
            "validation_flags": _flags_json(res),
            "corroborated": 1 if row.get("corroborated") else 0,
            "adoption_evidence": _s(row.get("adoption_evidence")),
            "implementation_basis": _s(row.get("implementation_basis")),
            "adoption_evidence_verified": (
                1 if row.get("adoption_evidence_verified") else 0
            ),
            "override_reason": _s(row.get("override_reason")),
            "created_at": now,
            "updated_at": now,
        }
        db.insert("events", values)
        created += 1

    return {
        "created": created,
        "already_existed": already_existed,
        "skipped_with_reason": skipped,
    }


# ---- update -------------------------------------------------------------

def update_event_fields(db, event_id, changes, who) -> dict:
    row = db.get("events", {"event_id": event_id})
    if row is None:
        raise ValueError(f"no event with event_id={event_id}")
    event = dict(row)

    vocab = _load_vocab()

    validated: dict = {}
    for field, value in changes.items():
        if field not in _EDITABLE_FIELDS:
            raise ValueError(f"field {field!r} is not editable")
        coerced = _coerce_for_storage(field, value)
        if field in _CONTROLLED_FIELDS:
            if not _valid_controlled(field, coerced, vocab):
                raise ValueError(
                    f"{field} value {value!r} is not in the vocabulary "
                    "and not blank"
                )
        validated[field] = coerced

    now = _utcnow()
    applied: dict = {}
    for field, new in validated.items():
        old = event.get(field)
        if _values_equal(old, new):
            continue
        db.insert("audit_log", {
            "event_id": event_id,
            "field": field,
            "old_value": _audit_str(old),
            "new_value": _audit_str(new),
            "changed_at": now,
            "changed_by": who,
        })
        applied[field] = new

    if applied:
        db.update("events", {"event_id": event_id}, applied)
        event.update(applied)

    if event.get("status") in ("pending", "needs_official_source", "approved"):
        res = _revalidate(db, event)
        new_status = _derive_status_after_update(res, event.get("status"))
        event["confidence"] = res.get("confidence")
        event["validation_flags"] = _flags_json(res)
        event["updated_at"] = now
        event["status"] = new_status
        db.update("events", {"event_id": event_id}, {
            "confidence": event["confidence"],
            "validation_flags": event["validation_flags"],
            "updated_at": event["updated_at"],
            "status": event["status"],
        })

    return dict(db.get("events", {"event_id": event_id}))


# ---- approve / reject ---------------------------------------------------

def approve_event(db, event_id) -> dict:
    row = db.get("events", {"event_id": event_id})
    if row is None:
        raise ValueError(f"no event with event_id={event_id}")
    event = dict(row)
    if event.get("status") in ("exported", "rejected"):
        raise ValueError(
            f"cannot approve event in status {event['status']!r}"
        )
    res = _revalidate(db, event)
    if res.get("blocked"):
        codes = ", ".join(
            f.get("code") or "?" for f in res.get("hard_failures") or []
        )
        raise ValueError(f"cannot approve: validation blocked ({codes})")
    now = _utcnow()
    db.update("events", {"event_id": event_id}, {
        "status": "approved",
        "approved_at": now,
        "updated_at": now,
        "confidence": res.get("confidence"),
        "validation_flags": _flags_json(res),
    })
    return dict(db.get("events", {"event_id": event_id}))


def reject_event(db, event_id, reason_code, notes) -> dict:
    if reason_code not in REJECTION_REASONS:
        raise ValueError(f"unknown rejection reason: {reason_code!r}")
    row = db.get("events", {"event_id": event_id})
    if row is None:
        raise ValueError(f"no event with event_id={event_id}")
    event = dict(row)
    if event.get("status") == "exported":
        raise ValueError("cannot reject an exported event")
    now = _utcnow()
    db.update("events", {"event_id": event_id}, {
        "status": "rejected",
        "rejection_reason": reason_code,
        "reviewer_notes": notes or "",
        "updated_at": now,
    })
    return dict(db.get("events", {"event_id": event_id}))

# ---- read-only validation for the review app ---------------------------

def validate_event(db, event_id) -> dict | None:
    """Re-run validation for an event WITHOUT writing anything."""
    row = db.get("events", {"event_id": event_id})
    if row is None:
        return None
    return _revalidate(db, dict(row))