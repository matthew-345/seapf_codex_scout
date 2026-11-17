"""Source registry: import config/sources_raw.csv into the sources table.

This module is the ONLY place that turns the raw CSV into rows. Stages that
come later (audit, discovery, prefilter) read sources from the DB.

Design notes
------------
- Fields SEAPF sets by hand are never overwritten on re-import:
    tier (once tier_confirmed = 1), method, feed_url, frequency,
    state_controlled, notes
- Fields the CSV legitimately changes (name, country, country_raw, type,
  source_type_raw, tier_suggested, url, official_domain, flags, audit_notes)
  ARE updated.
- Duplicates are marked with is_duplicate_of. Nothing is ever deleted.
- Re-running the import on the same CSV is idempotent.
- URL and Feed cells containing only a placeholder marker
  (-, –, —, N/A, n/a, none, or blank) are treated as BLANK.
- URL cells that are BLANK: no_url flag, method = "manual" (unless a valid
  Feed is present, in which case method = "rss").
- Feed cells:
    * valid http(s) URL  -> stored in feed_url, method = "rss".
    * placeholder/blank  -> ignored.
    * non-blank, non-http -> NOT stored; adds "bad_feed" flag and an
      audit_notes line; also listed in the import report.
- Duplicate handling:
    * Two rows sharing a normalised URL  -> one primary, the rest duplicates.
    * Two rows sharing a normalised name -> one primary, the rest duplicates.
    * The FIRST occurrence becomes the primary; every later occurrence is
      imported as its own DB row with is_duplicate_of set to that primary.
    * Re-imports are idempotent: an existing duplicate with the same name
      under the same primary is updated rather than inserted again.
- Every CSV row with a non-blank Source Name is imported. Blank-Name rows are
  the only rows that cannot be imported (there is nothing to identify them
  by), and they are listed in the report under "Skipped rows" with their
  file row number and the reason.
"""
from __future__ import annotations

import csv
import io
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scout import db as scout_db
from scout import urlutil
from scout.config import REPO_ROOT, _load_yaml
from scout.log import get_logger

log = get_logger("registry")

SRC_COLUMNS_PATH = REPO_ROOT / "config" / "source_columns.yaml"
COUNTRY_MAP_PATH = REPO_ROOT / "config" / "country_map.yaml"
SOURCE_RULES_PATH = REPO_ROOT / "config" / "source_rules.yaml"

_DASHES: tuple[str, ...] = (" - ", " – ", " — ")

# Placeholder markers that mean "blank" for URL and Feed cells. Matched
# case-insensitively after stripping whitespace. Empty strings are handled
# separately.
_NO_URL_MARKERS: frozenset[str] = frozenset({"-", "–", "—", "n/a", "none"})

# Fields SEAPF owns once set. Never overwrite a non-NULL value for these
# during a raw-CSV import. (tier is owned only when tier_confirmed = 1.)
_OWNED_FIELDS = frozenset(
    {"method", "feed_url", "frequency", "state_controlled", "notes"}
)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _load_source_columns() -> dict:
    return _load_yaml(SRC_COLUMNS_PATH)


def _load_country_map() -> dict:
    return _load_yaml(COUNTRY_MAP_PATH)


def _load_source_rules() -> dict:
    return _load_yaml(SOURCE_RULES_PATH)


# ---------------------------------------------------------------------------
# Row parsing helpers
# ---------------------------------------------------------------------------

def _normalize_url_input(url: str | None) -> str:
    """Return the trimmed URL, or "" when the cell is a placeholder / blank."""
    if url is None:
        return ""
    stripped = url.strip()
    if not stripped:
        return ""
    if stripped.lower() in _NO_URL_MARKERS:
        return ""
    return stripped


def _normalize_feed_input(feed: str | None) -> tuple[str, bool]:
    """Return (feed_url, is_bad).

    - None / blank / placeholder -> ("", False)
    - valid http(s) URL          -> (trimmed_url, False)
    - anything else              -> ("", True)   # bad_feed
    """
    if feed is None:
        return "", False
    stripped = feed.strip()
    if not stripped:
        return "", False
    if stripped.lower() in _NO_URL_MARKERS:
        return "", False
    lower = stripped.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        return "", True
    return stripped, False


def extract_country_raw(name: str) -> str:
    """Return the text before the first " - ", " – " or " — " in name."""
    if not name:
        return ""
    for dash in _DASHES:
        idx = name.find(dash)
        if idx != -1:
            return name[:idx].strip()
    return ""


def map_country(country_raw: str, country_map: dict) -> tuple[str, bool]:
    """Map a country prefix to the exact Codex country name."""
    if not country_raw:
        return "", False
    prefixes = country_map.get("prefixes", {}) or {}
    if country_raw in prefixes:
        return str(prefixes[country_raw]), True
    return "", False


def suggest_tier(type_text: str, rules: dict) -> tuple[str, str]:
    """Return (tier_suggested, note). note is '' if a rule matched."""
    if not type_text or not type_text.strip():
        return "", "Needs tier: Type is blank."
    lower = type_text.lower()
    for rule in rules.get("tier_rules", []) or []:
        tier = str(rule.get("tier", "") or "")
        for kw in rule.get("keywords", []) or []:
            if kw and kw.lower() in lower:
                return tier, ""
    return "", "Needs tier: no keyword in Type matched."


def apply_known_flags(name: str, rules: dict) -> dict:
    """Return {'flags': [...], 'state_controlled': int|None, 'notes': str}."""
    result: dict[str, Any] = {"flags": [], "state_controlled": None, "notes": ""}
    if not name:
        return result
    known = rules.get("known_flags", {}) or {}
    lower_name = name.lower()
    notes: list[str] = []
    for key, spec in known.items():
        if not key:
            continue
        if key.lower() in lower_name:
            for flag in spec.get("flags", []) or []:
                if flag and flag not in result["flags"]:
                    result["flags"].append(flag)
            if spec.get("state_controlled") is not None:
                result["state_controlled"] = int(spec["state_controlled"])
            note = spec.get("note")
            if note:
                notes.append(str(note))
    result["notes"] = " ".join(notes)
    return result


def _detect_delimiter(text: str) -> str:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    return "\t" if "\t" in first_line else ","


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV or TSV. Returns (headers_trimmed, list_of_row_dicts)."""
    raw = path.read_text(encoding="utf-8-sig")
    if not raw.strip():
        return [], []
    delimiter = _detect_delimiter(raw)
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows = list(reader)
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    while header and header[-1] == "":
        header.pop()
    out: list[dict[str, str]] = []
    for row in rows[1:]:
        if not any(cell.strip() for cell in row):
            continue
        padded = list(row) + [""] * max(0, len(header) - len(row))
        out.append({header[i]: padded[i].strip() for i in range(len(header))})
    return header, out


def _find_header_case_insensitive(header: list[str], wanted: str | None) -> str | None:
    """Return the actual header name matching `wanted` case-insensitively."""
    if not wanted:
        return None
    wanted_lower = wanted.lower()
    for h in header:
        if h.lower() == wanted_lower:
            return h
    return None


def _read_raw_csv(path: Path) -> list[dict[str, str]]:
    """Read the raw source CSV.

    Requires the three mapped columns. The Feed column is OPTIONAL: if
    config/source_columns.yaml has a `feed_url_column` and the CSV contains a
    column with that name (case-insensitive), its value is captured under the
    key "feed". Otherwise "feed" is "" for every row.
    """
    columns_cfg = _load_source_columns()
    required = {
        "source_name": columns_cfg.get("source_name", "Source Name"),
        "type": columns_cfg.get("type", "Type"),
        "url": columns_cfg.get("url", "URL"),
    }
    feed_column_cfg = columns_cfg.get("feed_url_column")

    header, rows = _read_csv(path)
    missing = [v for v in required.values() if v not in header]
    if missing:
        raise ValueError(
            "Source CSV is missing required column(s): "
            f"{missing}. Real columns are: {header}. "
            "Expected column names are configured in config/source_columns.yaml."
        )

    feed_header = _find_header_case_insensitive(header, feed_column_cfg)
    if feed_column_cfg and feed_header is None:
        log.info(
            "Optional Feed column %r not present in %s; continuing without it.",
            feed_column_cfg,
            path,
        )

    out: list[dict[str, str]] = []
    for r in rows:
        rec = {
            "source_name": r.get(required["source_name"], "").strip(),
            "type": r.get(required["type"], "").strip(),
            "url": r.get(required["url"], "").strip(),
            "feed": (r.get(feed_header, "") if feed_header else "").strip(),
        }
        out.append(rec)
    return out


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Transform raw CSV row -> values dict
# ---------------------------------------------------------------------------

def _apply_row(row: dict, rules: dict, country_map: dict) -> dict:
    """Turn one raw CSV row into a dict of column values for the sources table."""
    name = row["source_name"]
    type_text = row["type"]
    url = _normalize_url_input(row["url"])
    feed_raw = row.get("feed", "") or ""
    feed_url, feed_bad = _normalize_feed_input(feed_raw)

    country_raw = extract_country_raw(name)
    country, _mapped = map_country(country_raw, country_map)
    tier_suggested, tier_note = suggest_tier(type_text, rules)
    known = apply_known_flags(name, rules)

    flags: list[str] = list(known["flags"])
    if not url and "no_url" not in flags:
        flags.append("no_url")
    if feed_bad and "bad_feed" not in flags:
        flags.append("bad_feed")

    oos = [c.lower() for c in (rules.get("out_of_scope_countries") or [])]
    if country_raw and country_raw.lower() in oos and "out_of_scope" not in flags:
        flags.append("out_of_scope")

    if tier_note and "needs_tier" not in flags:
        flags.append("needs_tier")

    official_domain = urlutil.derive_domain(url) if url else ""

    values: dict[str, Any] = {
        "name": name,
        "country": country or None,
        "country_raw": country_raw or None,
        "type": type_text or None,
        "source_type_raw": type_text or None,
        "tier_suggested": tier_suggested or None,
        "url": url or None,
        "official_domain": official_domain or None,
        "flags": ",".join(flags) if flags else None,
        "state_controlled": known["state_controlled"],
    }

    # Feed / method logic (Task 2).  A valid Feed wins over the "no URL ->
    # manual" default.  A bad feed leaves method unset unless the URL is
    # also missing (in which case the original "manual" default applies).
    if feed_url:
        values["feed_url"] = feed_url
        values["method"] = "rss"
    elif not url:
        values["method"] = "manual"

    # Audit notes: tier hint + bad feed warning.  Only set when there is
    # something to say so we do not clobber notes set elsewhere on update.
    audit_notes_parts: list[str] = []
    if tier_note:
        audit_notes_parts.append(tier_note)
    if feed_bad:
        audit_notes_parts.append(
            "Feed value is not a valid http(s) URL; not stored."
        )
    if audit_notes_parts:
        values["audit_notes"] = "; ".join(audit_notes_parts)

    if known["notes"]:
        values["notes"] = known["notes"]

    return values


# ---------------------------------------------------------------------------
# DB lookups
# ---------------------------------------------------------------------------

def _find_primary_by_name(
    database: scout_db.Database, name_norm: str
) -> dict | None:
    """Find an existing non-duplicate source whose normalised name matches."""
    if not name_norm:
        return None
    rows = database.query(
        "SELECT * FROM sources WHERE is_duplicate_of IS NULL "
        "ORDER BY source_id ASC"
    )
    for row in rows:
        row_name = row["name"]
        if row_name and urlutil.normalize_name(row_name) == name_norm:
            return dict(row)
    return None


def _find_primary_by_url(
    database: scout_db.Database, url_norm: str
) -> dict | None:
    """Find an existing non-duplicate source whose normalised URL matches."""
    if not url_norm:
        return None
    rows = database.query(
        "SELECT * FROM sources WHERE is_duplicate_of IS NULL "
        "ORDER BY source_id ASC"
    )
    for row in rows:
        row_url = row["url"]
        if row_url and urlutil.normalize_url(row_url) == url_norm:
            return dict(row)
    return None


def _find_dup_by_name(
    database: scout_db.Database, primary_id: int, name_norm: str
) -> dict | None:
    """Find an existing duplicate of primary_id whose name matches."""
    if not name_norm:
        return None
    rows = database.query(
        "SELECT * FROM sources WHERE is_duplicate_of = ? ORDER BY source_id ASC",
        [primary_id],
    )
    for row in rows:
        row_name = row["name"]
        if row_name and urlutil.normalize_name(row_name) == name_norm:
            return dict(row)
    return None


# ---------------------------------------------------------------------------
# Hand-set protection
# ---------------------------------------------------------------------------

def _is_owned(field: str, existing: dict | None) -> bool:
    """Is this field owned by SEAPF on the existing row? (Never overwrite.)"""
    if existing is None:
        return False
    if field == "tier":
        return bool(existing.get("tier_confirmed"))
    if field in _OWNED_FIELDS:
        return existing.get(field) is not None
    return False


def _build_update_values(values: dict, existing: dict) -> dict:
    """Return the subset of `values` safe to write on an update."""
    update: dict[str, Any] = {}
    for field, val in values.items():
        if _is_owned(field, existing):
            if existing.get(field) is None:
                update[field] = val
        else:
            update[field] = val
    return update


# ---------------------------------------------------------------------------
# Import (raw CSV)
# ---------------------------------------------------------------------------

def _import_from_raw(csv_path: Path, database: scout_db.Database) -> dict:
    rules = _load_source_rules()
    country_map = _load_country_map()
    rows = _read_raw_csv(csv_path)

    inserted = 0
    updated = 0
    duplicates_inserted = 0
    skipped_details: list[dict] = []
    bad_feed_details: list[dict] = []
    feed_supplied_count = 0
    primary_by_key: dict[str, int] = {}

    for row_idx, row in enumerate(rows, start=2):  # row 1 is the header
        values = _apply_row(row, rules, country_map)
        name = (values.get("name") or "").strip()
        if not name:
            log.warning(
                "Skipping row with blank Source Name (row %d): %r",
                row_idx,
                row,
            )
            skipped_details.append(
                {
                    "row_number": row_idx,
                    "name": "",
                    "reason": "Source Name is blank",
                }
            )
            continue

        # Feed statistics: count what the CSV supplied, independent of what
        # the DB ends up storing (hand-set feed_url wins on update).
        if values.get("feed_url"):
            feed_supplied_count += 1
        elif "bad_feed" in (values.get("flags") or ""):
            feed_supplied_count += 1
            bad_feed_details.append(
                {
                    "row_number": row_idx,
                    "name": name,
                    "value": (row.get("feed", "") or "").strip(),
                }
            )

        url = values.get("url") or ""
        url_norm = urlutil.normalize_url(url) if url else ""
        name_norm = urlutil.normalize_name(name)
        key = url_norm if url_norm else f"name:{name_norm}"

        # ---- 1. Intra-CSV duplicate of an earlier row ------------------
        if key in primary_by_key:
            primary_id = primary_by_key[key]
            existing_dup = _find_dup_by_name(database, primary_id, name_norm)
            if existing_dup:
                update_values = _build_update_values(values, existing_dup)
                if update_values:
                    database.update(
                        "sources",
                        {"source_id": existing_dup["source_id"]},
                        update_values,
                    )
                    updated += 1
            else:
                insert_values = dict(values)
                insert_values["is_duplicate_of"] = primary_id
                database.insert("sources", insert_values)
                duplicates_inserted += 1
            continue

        # ---- 2. Match an existing DB primary (re-import safety) --------
        candidate = _find_primary_by_name(database, name_norm)
        if candidate is None:
            candidate = _find_primary_by_url(database, url_norm)

        # ---- 3. No DB match: this row is a brand-new primary -----------
        if candidate is None:
            sid = database.insert("sources", dict(values))
            primary_by_key[key] = sid
            inserted += 1
            continue

        # ---- 4. DB match found: update exact, duplicate otherwise ------
        cand_url_norm = (
            urlutil.normalize_url(candidate["url"]) if candidate["url"] else ""
        )
        cand_name_norm = (
            urlutil.normalize_name(candidate["name"]) if candidate["name"] else ""
        )
        url_matches = bool(url_norm) and cand_url_norm == url_norm
        name_matches = bool(name_norm) and cand_name_norm == name_norm

        if url_matches and name_matches:
            update_values = _build_update_values(values, candidate)
            if update_values:
                database.update(
                    "sources",
                    {"source_id": candidate["source_id"]},
                    update_values,
                )
                updated += 1
        else:
            existing_dup = _find_dup_by_name(
                database, candidate["source_id"], name_norm
            )
            if existing_dup:
                update_values = _build_update_values(values, existing_dup)
                if update_values:
                    database.update(
                        "sources",
                        {"source_id": existing_dup["source_id"]},
                        update_values,
                    )
                    updated += 1
            else:
                insert_values = dict(values)
                insert_values["is_duplicate_of"] = candidate["source_id"]
                database.insert("sources", insert_values)
                duplicates_inserted += 1

        primary_by_key[key] = candidate["source_id"]

    rows_read = len(rows)
    rows_skipped = len(skipped_details)
    rows_processed = inserted + updated + duplicates_inserted

    log.info(
        "Import complete: read=%d processed=%d skipped=%d "
        "(inserted=%d, updated=%d, duplicates=%d, feeds_supplied=%d).",
        rows_read, rows_processed, rows_skipped,
        inserted, updated, duplicates_inserted, feed_supplied_count,
    )

    report = build_import_report(
        database,
        rules=rules,
        rows_read=rows_read,
        rows_processed=rows_processed,
        rows_skipped=rows_skipped,
        skipped_details=skipped_details,
        feed_supplied_count=feed_supplied_count,
        bad_feed_details=bad_feed_details,
    )

    return {
        "inserted": inserted,
        "updated": updated,
        "duplicates_inserted": duplicates_inserted,
        "rows_read": rows_read,
        "rows_processed": rows_processed,
        "rows_skipped": rows_skipped,
        "skipped": rows_skipped,  # backward-compat alias
        "skipped_details": skipped_details,
        "feed_supplied_count": feed_supplied_count,
        "bad_feed_details": bad_feed_details,
        "report": report,
    }


# ---------------------------------------------------------------------------
# Import (from export) — applies hand edits
# ---------------------------------------------------------------------------

_EXPORT_EDITABLE = (
    "tier",
    "tier_confirmed",
    "method",
    "feed_url",
    "frequency",
    "state_controlled",
    "notes",
    "language",
)


def _import_from_export(export_path: Path, database: scout_db.Database) -> dict:
    header, rows = _read_csv(export_path)
    if "source_id" not in header:
        raise ValueError(
            "Export CSV is missing the 'source_id' column. "
            f"Real columns are: {header}. "
            "Did you edit and re-save the export without that column?"
        )
    updated = 0
    skipped = 0
    for row in rows:
        sid_raw = (row.get("source_id") or "").strip()
        if not sid_raw:
            skipped += 1
            continue
        try:
            sid = int(sid_raw)
        except ValueError:
            skipped += 1
            continue
        existing = database.get("sources", {"source_id": sid})
        if not existing:
            log.warning("Skipping export row: source_id %s not in DB.", sid)
            skipped += 1
            continue
        update: dict[str, Any] = {}
        for field in _EXPORT_EDITABLE:
            if field not in row:
                continue
            raw_val = row[field]
            if raw_val == "":
                update[field] = None
                continue
            if field in ("tier_confirmed", "state_controlled"):
                try:
                    update[field] = int(raw_val)
                except ValueError:
                    update[field] = None
            else:
                update[field] = raw_val
        if update:
            database.update("sources", {"source_id": sid}, update)
            updated += 1

    log.info("Export re-import: %d updated, %d skipped.", updated, skipped)
    return {"updated": updated, "skipped": skipped}


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def import_sources(
    csv_path: str | Path,
    database: scout_db.Database,
    from_export: bool = False,
) -> dict:
    """Import sources. Returns a dict with counts and (for raw CSV) a report."""
    path = Path(csv_path)
    if from_export:
        return _import_from_export(path, database)
    return _import_from_raw(path, database)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_import_report(
    database: scout_db.Database,
    rules: dict | None = None,
    rows_read: int = 0,
    rows_processed: int = 0,
    rows_skipped: int = 0,
    skipped_details: list[dict] | None = None,
    feed_supplied_count: int = 0,
    bad_feed_details: list[dict] | None = None,
) -> str:
    """Return a plain-English import report as a string.

    The count parameters are supplied by `_import_from_raw` so that any row
    dropped from the file and any bad Feed cell are visible. When the report
    is rendered on its own, they default to 0 / None.
    """
    rules = rules or _load_source_rules()
    bad_feed_details = bad_feed_details or []
    lines: list[str] = []
    lines.append("CODEX SCOUT — SOURCE IMPORT REPORT")
    lines.append(f"Generated: {_utcnow()}")
    lines.append("")

    total = database.query("SELECT COUNT(*) AS c FROM sources")[0]["c"]
    dup_count = database.query(
        "SELECT COUNT(*) AS c FROM sources WHERE is_duplicate_of IS NOT NULL"
    )[0]["c"]

    # ------------------------------------------------------------------
    # IMPORT COUNTS
    # ------------------------------------------------------------------
    lines.append("IMPORT COUNTS")
    lines.append("-------------")
    lines.append(f"  Rows read from file: {rows_read}")
    lines.append(f"  Rows processed this import: {rows_processed}")
    lines.append(f"  Rows skipped this import: {rows_skipped}")
    difference = rows_read - rows_processed - rows_skipped
    lines.append(f"  Difference (read - processed - skipped): {difference}")
    lines.append(f"  Rows in database (all sources): {total}")
    if skipped_details:
        lines.append("  Skipped rows (in file but not imported):")
        for s in skipped_details:
            lines.append(
                f"    - row {s['row_number']}: {s['reason']} "
                f"(Source Name was {s.get('name', '')!r})"
            )
    lines.append("")

    # ------------------------------------------------------------------
    # FEED COLUMN
    # ------------------------------------------------------------------
    lines.append("FEED COLUMN")
    lines.append("-----------")
    lines.append(f"  Rows with a Feed supplied: {feed_supplied_count}")
    if bad_feed_details:
        lines.append("  Rows with a bad feed (not stored):")
        for b in bad_feed_details:
            lines.append(
                f"    - row {b['row_number']}: {b['name']} "
                f"(value: {b['value']!r})"
            )
    else:
        lines.append("  Rows with a bad feed (not stored): (none)")
    lines.append("")

    # ------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------
    country_rows = database.query(
        "SELECT COALESCE(country, '(unmapped)') AS c, COUNT(*) AS n "
        "FROM sources GROUP BY COALESCE(country, '(unmapped)') ORDER BY n DESC, c ASC"
    )
    tier_rows = database.query(
        "SELECT COALESCE(tier_suggested, '(none)') AS t, COUNT(*) AS n "
        "FROM sources GROUP BY COALESCE(tier_suggested, '(none)') ORDER BY t ASC"
    )
    method_rows = database.query(
        "SELECT COALESCE(method, '(blank)') AS m, COUNT(*) AS n "
        "FROM sources GROUP BY COALESCE(method, '(blank)') ORDER BY m ASC"
    )

    lines.append("SUMMARY")
    lines.append("-------")
    lines.append(f"Total rows in sources table: {total}")
    lines.append(f"Duplicates marked (is_duplicate_of not null): {dup_count}")
    lines.append("")

    lines.append("BY COUNTRY")
    lines.append("----------")
    for r in country_rows:
        lines.append(f"  {r['c']}: {r['n']}")
    lines.append("")

    lines.append("BY TIER SUGGESTED")
    lines.append("-----------------")
    for r in tier_rows:
        lines.append(f"  {r['t']}: {r['n']}")
    lines.append("")

    lines.append("BY METHOD")
    lines.append("---------")
    for r in method_rows:
        lines.append(f"  {r['m']}: {r['n']}")
    lines.append("")

    # Rows with no URL
    no_url = database.query(
        "SELECT source_id, name FROM sources "
        "WHERE url IS NULL OR TRIM(url) = '' ORDER BY source_id ASC"
    )
    lines.append("ROWS WITH NO URL")
    lines.append("----------------")
    if not no_url:
        lines.append("  (none)")
    else:
        for r in no_url:
            lines.append(f"  - [{r['source_id']}] {r['name']}")
    lines.append("")

    # Unmapped country prefixes
    unmapped = database.query(
        "SELECT country_raw, COUNT(*) AS n FROM sources "
        "WHERE country IS NULL AND country_raw IS NOT NULL "
        "GROUP BY country_raw ORDER BY n DESC, country_raw ASC"
    )
    lines.append("UNMAPPED COUNTRY PREFIXES")
    lines.append("-------------------------")
    if not unmapped:
        lines.append("  (none)")
    else:
        for r in unmapped:
            suffix = "source" if r["n"] == 1 else "sources"
            lines.append(f"  \"{r['country_raw']}\": {r['n']} {suffix}")
    lines.append("")

    # Duplicates
    dups = database.query(
        "SELECT source_id, name, url, is_duplicate_of FROM sources "
        "WHERE is_duplicate_of IS NOT NULL ORDER BY source_id ASC"
    )
    lines.append("DUPLICATES")
    lines.append("----------")
    if not dups:
        lines.append("  (none)")
    else:
        for d in dups:
            primary = database.get("sources", {"source_id": d["is_duplicate_of"]})
            primary_name = primary["name"] if primary else "?"
            lines.append(
                f"  - [{d['source_id']}] {d['name']} "
                f"-> duplicate of [{d['is_duplicate_of']}] {primary_name}"
            )
    lines.append("")

    # Flagged sources
    flagged = database.query(
        "SELECT source_id, name, flags, notes FROM sources "
        "WHERE flags IS NOT NULL AND TRIM(flags) != '' ORDER BY source_id ASC"
    )
    lines.append("FLAGGED SOURCES WITH NOTES")
    lines.append("--------------------------")
    if not flagged:
        lines.append("  (none)")
    else:
        for f in flagged:
            flag_list = [x.strip() for x in (f["flags"] or "").split(",") if x.strip()]
            flag_str = ", ".join(flag_list)
            note = (f["notes"] or "").strip()
            if note:
                lines.append(f"  - {f['name']}: {flag_str} — {note}")
            else:
                lines.append(f"  - {f['name']}: {flag_str}")
    lines.append("")

    # Wanted but missing
    wanted = rules.get("wanted_sources") or []
    all_names = [r["name"].lower() for r in database.query("SELECT name FROM sources")]
    missing = [w for w in wanted if not any(w.lower() in n for n in all_names)]
    lines.append("WANTED SOURCES MISSING FROM REGISTRY")
    lines.append("------------------------------------")
    if not missing:
        lines.append("  (none — all wanted sources are present)")
    else:
        for w in missing:
            lines.append(f"  - {w}")
    lines.append("")

    # Counts by flags
    flag_counter: Counter[str] = Counter()
    for f in flagged:
        for x in (f["flags"] or "").split(","):
            x = x.strip()
            if x:
                flag_counter[x] += 1
    if flag_counter:
        lines.append("FLAG COUNTS")
        lines.append("-----------")
        for flag, n in sorted(flag_counter.items()):
            lines.append(f"  {flag}: {n}")
        lines.append("")

    return "\n".join(lines)