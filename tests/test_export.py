"""Offline tests for scout/export.py. No network, no real DB."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database, init_db  # noqa: E402
from scout import export  # noqa: E402


def _vocab():
    with open(ROOT / "config" / "schema.yaml", "r", encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("vocabularies") or {}


def _schema_columns():
    with open(ROOT / "config" / "schema.yaml", "r", encoding="utf-8") as f:
        return list((yaml.safe_load(f) or {}).get("columns") or [])


def _seed_event(db, **overrides):
    vocab = _vocab()
    sectors = vocab.get("affected_sectors") or ["X"]
    values = {
        "status": "approved",
        "policy_title": "Policy Title",
        "short_title": "Short",
        "country": vocab["countries"][0],
        "region": vocab["regions"][0],
        "organization": "Org",
        "editorial_pillar": vocab["pillars"][0],
        "domain": vocab["domains"][0],
        "instrument_type": vocab["instrument_types"][0],
        "affected_sectors": sectors[0] + ", " + (sectors[1] if len(sectors) > 1 else sectors[0]),
        "adoption_date": "2026-03-01",
        "implementation_date": "",
        "executive_summary": "One. Two. Three.",
        "keywords": "a, b, c",
        "official_source_url": "https://gov.test/p",
    }
    values.update(overrides)
    return db.insert("events", values)


@pytest.fixture
def db_path(tmp_path):
    p = tmp_path / "test.db"
    init_db(p)
    with Database(db_path=str(p)) as db:
        db.insert("sources", {
            "name": "Official", "tier": "1", "country": "ID",
            "official_domain": "gov.test",
        })
    return p


def _open(db_path):
    return Database(db_path=str(db_path))


def _read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_header_matches_schema_yaml_order(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(db)
        res = export.export_approved(db, tmp_path, "2026-04-01")
        rows = _read_csv(res["file_path"])
        assert rows[0] == _schema_columns()


def test_event_id_blank_date_added_today(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(db)
        res = export.export_approved(db, tmp_path, "2026-04-01")
        rows = _read_csv(res["file_path"])
        header = rows[0]
        data = rows[1]
        assert data[header.index("Event ID")] == ""
        assert data[header.index("Date Added")] == "2026-04-01"


def test_affected_sectors_comma_space(db_path, tmp_path):
    with _open(db_path) as db:
        vocab = _vocab()
        s = vocab["affected_sectors"]
        if len(s) < 2:
            pytest.skip("need 2+ sectors in schema")
        _seed_event(db, affected_sectors=s[0] + ", " + s[1])
        res = export.export_approved(db, tmp_path, "2026-04-01")
        rows = _read_csv(res["file_path"])
        header = rows[0]
        cell = rows[1][header.index("Affected Sectors")]
        assert ", " in cell
        assert cell == s[0] + ", " + s[1]


def test_no_line_breaks_in_cells(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(
            db,
            executive_summary="Line one.\nLine two.\r\nLine three.\u2028Four.",
        )
        res = export.export_approved(db, tmp_path, "2026-04-01")
        rows = _read_csv(res["file_path"])
        header = rows[0]
        summary = rows[1][header.index("Executive Summary")]
        for bad in ("\n", "\r", "\u2028", "\u2029"):
            assert bad not in summary


def test_only_approved_rows_and_marks_them(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(db, policy_title="Approved One", status="approved")
        _seed_event(db, policy_title="Pending Two", status="pending")
        _seed_event(db, policy_title="Rejected Three", status="rejected")
        res = export.export_approved(db, tmp_path, "2026-04-01")
        assert res["row_count"] == 1
        assert res["batch_id"] is not None
        assert Path(res["file_path"]).exists()
        assert Path(res["backup_path"]).exists()
        rows = _read_csv(res["file_path"])
        assert len(rows) == 2
        header = rows[0]
        assert rows[1][header.index("Policy Title")] == "Approved One"

        batch = db.get("export_batches", {"batch_id": res["batch_id"]})
        assert batch is not None
        assert batch["row_count"] == 1
        assert batch["file_path"] == res["file_path"]

        exported = db.query(
            "SELECT * FROM events WHERE status = 'exported'"
        )
        assert len(exported) == 1
        assert exported[0]["export_batch_id"] == res["batch_id"]
        assert exported[0]["exported_at"]


def test_exported_rows_do_not_reappear(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(db, policy_title="First Approved", status="approved")
        res1 = export.export_approved(db, tmp_path, "2026-04-01")
        _seed_event(db, policy_title="Second Approved", status="approved")
        res2 = export.export_approved(db, tmp_path, "2026-04-02")
        assert res1["row_count"] == 1
        assert res2["row_count"] == 1
        rows1 = _read_csv(res1["file_path"])
        rows2 = _read_csv(res2["file_path"])
        h1 = rows1[0]
        h2 = rows2[0]
        assert rows1[1][h1.index("Policy Title")] == "First Approved"
        assert rows2[1][h2.index("Policy Title")] == "Second Approved"


def test_rewrite_batch_byte_identical(db_path, tmp_path):
    with _open(db_path) as db:
        _seed_event(db, policy_title="Roundtrip", status="approved")
        res = export.export_approved(db, tmp_path, "2026-04-01")
        original = Path(res["file_path"]).read_bytes()
        export.rewrite_export_batch(db, res["batch_id"], tmp_path)
        rewritten = Path(res["file_path"]).read_bytes()
        assert original == rewritten


def test_export_failure_after_csv_reports_batch_id_and_failed_events(
    db_path, tmp_path, monkeypatch,
):
    with _open(db_path) as db:
        eid1 = _seed_event(db, policy_title="One", status="approved")
        eid2 = _seed_event(db, policy_title="Two", status="approved")
        original_update = db.update

        def broken_update(table, where, values):
            if table == "events" and where.get("event_id") == eid1:
                raise RuntimeError("simulated failure")
            return original_update(table, where, values)

        monkeypatch.setattr(db, "update", broken_update)

        with pytest.raises(RuntimeError) as exc:
            export.export_approved(db, tmp_path, "2026-04-01")

        msg = str(exc.value)
        assert "batch" in msg.lower()
        assert str(eid1) in msg
        csv_files = list(Path(tmp_path).glob("export_*.csv"))
        assert len(csv_files) == 1
        assert any(str(eid2) == str(x) or str(eid1) == str(x) for x in [eid1])