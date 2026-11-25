"""CSV export of approved events for Codex Scout.

No network, no LLM. DB access via scout.db.Database only.
"""
from __future__ import annotations

import csv
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_SCHEMA_PATH = ROOT / "config" / "schema.yaml"

_DB_COLUMNS = {
    "Policy Title": "policy_title",
    "Short Title": "short_title",
    "Country": "country",
    "Region": "region",
    "Organization": "organization",
    "Editorial Pillar": "editorial_pillar",
    "Domain": "domain",
    "Instrument Type": "instrument_type",
    "Affected Sectors": "affected_sectors",
    "Adoption Date": "adoption_date",
    "Implementation Date": "implementation_date",
    "Executive Summary": "executive_summary",
    "Keywords": "keywords",
    "Official Source URL": "official_source_url",
}

_LINEBREAK_RE = re.compile(r"[\n\r\u2028\u2029]+")


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _date_str(today) -> str:
    if isinstance(today, str):
        return today
    if hasattr(today, "strftime"):
        return today.strftime("%Y-%m-%d")
    return str(today)


def _schema_columns() -> list[str]:
    with open(_SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = yaml.safe_load(f) or {}
    return list(schema.get("columns") or [])


def _column_map() -> dict[str, str]:
    cols = _schema_columns()
    mapping: dict[str, str] = {}
    for col in cols:
        if col == "Event ID":
            mapping[col] = "<blank>"
        elif col == "Date Added":
            mapping[col] = "<today>"
        elif col in _DB_COLUMNS:
            mapping[col] = _DB_COLUMNS[col]
        else:
            raise ValueError(
                f"export column {col!r} has no mapping to an events column; "
                "add it to _DB_COLUMNS or remove it from config/schema.yaml"
            )
    return mapping


def _coerce_cell(value) -> str:
    if value is None:
        return ""
    s = str(value)
    s = _LINEBREAK_RE.sub(" ", s)
    return s.strip()


def _cell_for(col: str, event: dict, date_added: str,
              mapping: dict[str, str]) -> str:
    target = mapping.get(col)
    if target is None:
        raise ValueError(f"export column {col!r} has no mapping")
    if target == "<blank>":
        return ""
    if target == "<today>":
        return date_added
    return _coerce_cell(event.get(target))


def _db_path(db) -> str | None:
    try:
        rows = db.query("PRAGMA database_list")
    except Exception:
        return None
    for r in rows:
        try:
            d = dict(r)
        except Exception:
            continue
        if d.get("name") == "main":
            f = d.get("file") or ""
            return f or None
    return None


def _row_values(event: dict, columns: list[str], date_added: str,
                mapping: dict[str, str]) -> list[str]:
    return [_cell_for(c, event, date_added, mapping) for c in columns]


def _open_csv(path: Path):
    return open(path, "w", encoding="utf-8", newline="")


def export_approved(db, out_dir, today) -> dict:
    columns = _schema_columns()
    mapping = _column_map()
    today_str = _date_str(today)
    now_iso = _utcnow()

    rows = db.query(
        "SELECT * FROM events "
        "WHERE status = 'approved' AND exported_at IS NULL "
        "ORDER BY event_id"
    )
    if not rows:
        return {
            "batch_id": None,
            "row_count": 0,
            "file_path": None,
            "backup_path": None,
        }

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fpath = out_dir_p / f"export_{stamp}.csv"
    suffix = 1
    while fpath.exists():
        fpath = out_dir_p / f"export_{stamp}_{suffix}.csv"
        suffix += 1

    with _open_csv(fpath) as f:
        w = csv.writer(f)
        w.writerow(columns)
        for ev in rows:
            w.writerow(_row_values(dict(ev), columns, today_str, mapping))

    batch_id = db.insert("export_batches", {
        "created_at": now_iso,
        "row_count": len(rows),
        "file_path": str(fpath),
    })

    failed: list[int] = []
    for ev in rows:
        eid = ev["event_id"]
        try:
            db.update("events", {"event_id": eid}, {
                "status": "exported",
                "exported_at": now_iso,
                "date_added": today_str,
                "export_batch_id": batch_id,
            })
        except Exception:
            failed.append(eid)

    if failed:
        raise RuntimeError(
            f"export batch {batch_id}: failed to update events "
            f"{failed}. CSV written to {fpath}. No backup made."
        )

    backup_path = None
    real_db = _db_path(db)
    if real_db:
        backup_path = f"{real_db}.bak-after-export-{batch_id}"
        shutil.copy2(real_db, backup_path)

    return {
        "batch_id": batch_id,
        "row_count": len(rows),
        "file_path": str(fpath),
        "backup_path": backup_path,
    }


def rewrite_export_batch(db, batch_id, out_dir) -> dict:
    columns = _schema_columns()
    mapping = _column_map()

    batch = db.get("export_batches", {"batch_id": batch_id})
    if batch is None:
        raise ValueError(f"no export_batches row for batch_id={batch_id}")

    rows = db.query(
        "SELECT * FROM events WHERE export_batch_id = ? ORDER BY event_id",
        [batch_id],
    )

    fpath = Path(batch["file_path"])
    with _open_csv(fpath) as f:
        w = csv.writer(f)
        w.writerow(columns)
        for ev in rows:
            ev_d = dict(ev)
            date_added = ev_d.get("date_added") or ""
            w.writerow(_row_values(ev_d, columns, date_added, mapping))

    return {
        "batch_id": batch_id,
        "row_count": len(rows),
        "file_path": str(fpath),
    }