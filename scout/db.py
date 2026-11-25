"""SQLite database layer for Codex Scout.

Only this module may import sqlite3. If SQLite is ever swapped for Supabase,
callers keep using Database insert/update/get/query and nothing else changes.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "codex.db"

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "sources",
        "runs",
        "candidates",
        "classifications",
        "classifications_archive",  # N2-F
        "events",
        "event_sources",
        "audit_log",
        "export_batches",
        "legacy_rows",
        "domain_suggestions",
        "sweeps",
        "sweep_coverage",
        "cost_ledger",
    }
)

LANE_FROM_DISCOVERED_VIA = {
    "inbox": "inbox",
    "rss": "registry",
    "sitemap": "registry",
    "page_change": "registry",
}

_INITIAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    source_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    country TEXT,
    country_raw TEXT,
    type TEXT,
    source_type_raw TEXT,
    tier TEXT,
    tier_suggested TEXT,
    tier_confirmed INTEGER NOT NULL DEFAULT 0,
    language TEXT,
    url TEXT,
    official_domain TEXT,
    method TEXT,
    feed_url TEXT,
    frequency TEXT,
    state_controlled INTEGER,
    last_checked TEXT,
    health TEXT,
    flags TEXT,
    http_status INTEGER,
    final_url TEXT,
    robots_status TEXT,
    has_rss INTEGER,
    has_sitemap INTEGER,
    sitemap_url TEXT,
    audit_notes TEXT,
    last_audited TEXT,
    is_duplicate_of INTEGER REFERENCES sources(source_id),
    notes TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    counts_json TEXT,
    errors TEXT,
    model_cost_estimate REAL,
    learning_mode_on INTEGER
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER REFERENCES sources(source_id),
    url TEXT NOT NULL,
    canonical_url TEXT,
    title TEXT,
    published_at TEXT,
    fetched_at TEXT,
    language TEXT,
    text_path TEXT,
    content_hash TEXT,
    discovered_via TEXT,
    stage TEXT NOT NULL DEFAULT 'new',
    failure_reason TEXT
);

CREATE TABLE IF NOT EXISTS classifications (
    candidate_id INTEGER PRIMARY KEY REFERENCES candidates(candidate_id),
    pass1_json TEXT,
    pass2_json TEXT,
    model TEXT,
    prompt_version TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL DEFAULT 'pending',
    date_added TEXT,
    policy_title TEXT,
    short_title TEXT,
    country TEXT,
    region TEXT,
    organization TEXT,
    editorial_pillar TEXT,
    domain TEXT,
    instrument_type TEXT,
    affected_sectors TEXT,
    adoption_date TEXT,
    implementation_date TEXT,
    executive_summary TEXT,
    keywords TEXT,
    official_source_url TEXT,
    pillar_reason TEXT,
    confidence TEXT,
    validation_flags TEXT,
    rejection_reason TEXT,
    reviewer_notes TEXT,
    override_reason TEXT,
    exported_at TEXT,
    original_language_title TEXT,
    adoption_date_precision TEXT,
    implementation_date_precision TEXT
);

CREATE TABLE IF NOT EXISTS event_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES events(event_id),
    candidate_id INTEGER REFERENCES candidates(candidate_id),
    url TEXT,
    tier TEXT,
    role TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER,
    field TEXT,
    old_value TEXT,
    new_value TEXT,
    changed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS export_batches (
    batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    row_count INTEGER,
    file_path TEXT
);

CREATE TABLE IF NOT EXISTS legacy_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sheet_row_number INTEGER,
    raw_values_json TEXT,
    rule_failures TEXT,
    suggested_fix TEXT,
    decision TEXT
);

CREATE TABLE IF NOT EXISTS domain_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL UNIQUE,
    first_seen_event_id INTEGER,
    status TEXT NOT NULL DEFAULT 'suggested'
);
"""

_SWEEPS_AND_COSTS_SQL = """
CREATE TABLE IF NOT EXISTS sweeps (
    sweep_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    lane         TEXT NOT NULL CHECK (lane IN ('registry','search')),
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','complete')),
    created_at   TEXT NOT NULL,
    completed_at TEXT,
    notes        TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sweeps_one_open_per_lane
    ON sweeps(lane) WHERE status = 'open';
CREATE TABLE IF NOT EXISTS sweep_coverage (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    sweep_id     INTEGER NOT NULL REFERENCES sweeps(sweep_id),
    lane         TEXT NOT NULL CHECK (lane IN ('registry','search')),
    country      TEXT NOT NULL,  -- free text on purpose: ASEAN, PIF and international bodies are not countries; T2 decides coverage keys
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','done','error')),
    started_at   TEXT,
    finished_at  TEXT,
    counts_json  TEXT,
    last_error   TEXT,
    UNIQUE (sweep_id, country)
);
CREATE TABLE IF NOT EXISTS cost_ledger (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    provider     TEXT NOT NULL CHECK (provider IN ('deepseek','perplexity')),
    lane         TEXT NOT NULL CHECK (lane IN ('registry','inbox','search')),
    run_id       INTEGER,
    candidate_id INTEGER REFERENCES candidates(candidate_id),
    units        INTEGER NOT NULL DEFAULT 0,
    amount_usd   REAL NOT NULL DEFAULT 0.0,
    created_at   TEXT NOT NULL
);
ALTER TABLE candidates ADD COLUMN lane TEXT
    CHECK (lane IS NULL OR lane IN ('registry','inbox','web_search'));
UPDATE candidates SET lane='inbox'
    WHERE lane IS NULL AND discovered_via='inbox';
UPDATE candidates SET lane='registry'
    WHERE lane IS NULL AND discovered_via IN ('rss','sitemap','page_change');
"""

_CLASSIFICATIONS_ARCHIVE_SQL = """
CREATE TABLE IF NOT EXISTS classifications_archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    pass1_json TEXT,
    pass2_json TEXT,
    model TEXT,
    prompt_version TEXT,
    created_at TEXT,
    archived_at TEXT NOT NULL
);
"""
_EVENTS_N4A_SQL = """
ALTER TABLE events ADD COLUMN candidate_id INTEGER REFERENCES candidates(candidate_id);
ALTER TABLE events ADD COLUMN instrument_type_confidence TEXT;
ALTER TABLE events ADD COLUMN corroborated INTEGER;
ALTER TABLE events ADD COLUMN adoption_evidence TEXT;
ALTER TABLE events ADD COLUMN implementation_basis TEXT;
ALTER TABLE events ADD COLUMN adoption_evidence_verified INTEGER;
ALTER TABLE events ADD COLUMN created_at TEXT;
ALTER TABLE events ADD COLUMN updated_at TEXT;
ALTER TABLE events ADD COLUMN approved_at TEXT;
ALTER TABLE events ADD COLUMN export_batch_id INTEGER REFERENCES export_batches(batch_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_candidate_id ON events(candidate_id) WHERE candidate_id IS NOT NULL;
ALTER TABLE audit_log ADD COLUMN changed_by TEXT;
"""

MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "initial schema", _INITIAL_SCHEMA_SQL),
    (2, "sweeps_and_costs", _SWEEPS_AND_COSTS_SQL),
    (3, "classifications_archive", _CLASSIFICATIONS_ARCHIVE_SQL),
    (4, "events_n4a", _EVENTS_N4A_SQL),
]


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _applied_versions(conn: sqlite3.Connection) -> set[int]:
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {row[0] for row in rows}


def _apply_migrations(conn: sqlite3.Connection) -> None:
    applied = _applied_versions(conn)
    for version, name, sql in MIGRATIONS:
        if version in applied:
            continue
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) "
            "VALUES (?, ?, ?)",
            (version, name, _utcnow()),
        )
        conn.commit()


def init_db(db_path: str | Path | None = None) -> Path:
    """Create the database file (if needed) and apply pending migrations.

    Safe to call repeatedly.
    """
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        _ensure_migrations_table(conn)
        _apply_migrations(conn)
    finally:
        conn.close()
    return path


class Database:
    """Thin wrapper around a SQLite connection. Only this class touches sqlite3."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.path: Path = init_db(db_path)
        self.conn: sqlite3.Connection = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        self.close()

    def _check_table(self, table: str) -> None:
        if table not in ALLOWED_TABLES:
            raise ValueError(f"Unknown table for Database helper: {table!r}")

    def insert(self, table: str, values: dict[str, Any]) -> int:
        self._check_table(table)
        if not values:
            raise ValueError("insert() requires at least one column")
        if table == "candidates" and "lane" not in values:
            values = dict(values)
            values["lane"] = LANE_FROM_DISCOVERED_VIA.get(
                values.get("discovered_via")
            )
        cols = list(values.keys())
        placeholders = ", ".join(["?"] * len(cols))
        sql = (
            f"INSERT INTO {table} ({', '.join(cols)}) "
            f"VALUES ({placeholders})"
        )
        cur = self.conn.execute(sql, [values[c] for c in cols])
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def update(
        self,
        table: str,
        where: dict[str, Any],
        values: dict[str, Any],
    ) -> int:
        self._check_table(table)
        if not values:
            return 0
        if not where:
            raise ValueError("update() requires a where clause")
        set_clause = ", ".join(f"{c} = ?" for c in values)
        where_clause = " AND ".join(f"{c} = ?" for c in where)
        sql = f"UPDATE {table} SET {set_clause} WHERE {where_clause}"
        params = list(values.values()) + list(where.values())
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return int(cur.rowcount)

    def get(self, table: str, where: dict[str, Any]) -> sqlite3.Row | None:
        self._check_table(table)
        if not where:
            raise ValueError("get() requires a where clause")
        where_clause = " AND ".join(f"{c} = ?" for c in where)
        sql = f"SELECT * FROM {table} WHERE {where_clause} LIMIT 1"
        cur = self.conn.execute(sql, list(where.values()))
        return cur.fetchone()

    def query(
        self,
        sql: str,
        params: Iterable[Any] | None = None,
    ) -> list[sqlite3.Row]:
        cur = self.conn.execute(sql, list(params or []))
        return list(cur.fetchall())

    # -- T1: sweeps, coverage, cost ledger -------------------------------

    def get_or_create_open_sweep(
        self,
        lane: str,
        countries: Iterable[str],
        notes: str | None = None,
    ) -> int:
        row = self.conn.execute(
            "SELECT sweep_id FROM sweeps "
            "WHERE lane = ? AND status = 'open' LIMIT 1",
            (lane,),
        ).fetchone()
        if row is None:
            cur = self.conn.execute(
                "INSERT INTO sweeps (lane, status, created_at, notes) "
                "VALUES (?, 'open', ?, ?)",
                (lane, _utcnow(), notes),
            )
            sweep_id = int(cur.lastrowid or 0)
        else:
            sweep_id = int(row[0])
        for country in countries:
            self.conn.execute(
                "INSERT OR IGNORE INTO sweep_coverage "
                "(sweep_id, lane, country, status) "
                "VALUES (?, ?, ?, 'pending')",
                (sweep_id, lane, country),
            )
        self.conn.commit()
        return sweep_id

    def list_unfinished_countries(self, sweep_id: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT country FROM sweep_coverage "
            "WHERE sweep_id = ? AND status IN ('pending','error') "
            "ORDER BY id",
            (sweep_id,),
        ).fetchall()
        return [row[0] for row in rows]

    def mark_country_pending(self, sweep_id: int, country: str) -> None:
        self.conn.execute(
            "UPDATE sweep_coverage SET status = 'pending', started_at = ?, "
            "finished_at = NULL, last_error = NULL "
            "WHERE sweep_id = ? AND country = ?",
            (_utcnow(), sweep_id, country),
        )
        self.conn.commit()

    def mark_country_done(
        self,
        sweep_id: int,
        country: str,
        counts: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            "UPDATE sweep_coverage SET status = 'done', counts_json = ?, "
            "finished_at = ?, last_error = NULL "
            "WHERE sweep_id = ? AND country = ?",
            (json.dumps(counts or {}), _utcnow(), sweep_id, country),
        )
        self.conn.commit()

    def mark_country_error(
        self, sweep_id: int, country: str, error: str
    ) -> None:
        self.conn.execute(
            "UPDATE sweep_coverage SET status = 'error', last_error = ?, "
            "finished_at = ? WHERE sweep_id = ? AND country = ?",
            (error, _utcnow(), sweep_id, country),
        )
        self.conn.commit()

    def try_close_sweep(self, sweep_id: int) -> bool:
        total = self.conn.execute(
            "SELECT COUNT(*) FROM sweep_coverage WHERE sweep_id = ?",
            (sweep_id,),
        ).fetchone()[0]
        if total == 0:
            return False
        not_done = self.conn.execute(
            "SELECT COUNT(*) FROM sweep_coverage "
            "WHERE sweep_id = ? AND status != 'done'",
            (sweep_id,),
        ).fetchone()[0]
        if not_done > 0:
            return False
        self.conn.execute(
            "UPDATE sweeps SET status = 'complete', completed_at = ? "
            "WHERE sweep_id = ?",
            (_utcnow(), sweep_id),
        )
        self.conn.commit()
        return True

    def record_cost(
        self,
        provider: str,
        lane: str,
        run_id: int | None,
        candidate_id: int | None,
        units: int,
        amount_usd: float,
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO cost_ledger "
            "(provider, lane, run_id, candidate_id, units, amount_usd, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                provider,
                lane,
                run_id,
                candidate_id,
                units,
                amount_usd,
                _utcnow(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def archive_classification(self, candidate_id: int) -> bool:
        """Copy the current classifications row into classifications_archive.

        Returns True if a row was archived, False if none existed. The
        classifications row itself is not modified; callers overwrite it next.
        """
        row = self.get("classifications", {"candidate_id": candidate_id})
        if row is None:
            return False
        self.conn.execute(
            "INSERT INTO classifications_archive "
            "(candidate_id, pass1_json, pass2_json, model, prompt_version, "
            "created_at, archived_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["candidate_id"],
                row["pass1_json"],
                row["pass2_json"],
                row["model"],
                row["prompt_version"],
                row["created_at"],
                _utcnow(),
            ),
        )
        self.conn.commit()
        return True

    # -- Read-only helpers for the validator report ---------------------

    def list_sources_for_context(self) -> list[dict]:
        """Every source's tier, url and official_domain. Read-only."""
        rows = self.query(
            "SELECT source_id, tier, url, official_domain FROM sources"
        )
        return [dict(r) for r in rows]

    def list_validation_rows(self) -> list[dict]:
        """Rows ready for the validator: v2 classifications with a real
        extracted payload. Read-only.

        Skips:
          - rows whose prompt_version does not contain pass2_v2
          - rows where pass2_json is NULL
          - rows where pass2.ok is not True or extracted is empty
          - rows where pass1.raw_json.pipeline_verdict.passed is explicitly False
        """
        rows = self.query(
            """
            SELECT cl.pass1_json, cl.pass2_json, cl.prompt_version,
                   c.candidate_id, c.url, c.canonical_url, c.title,
                   c.language,
                   s.source_id AS src_id, s.tier AS src_tier,
                   s.language AS src_language,
                   s.state_controlled AS src_state,
                   s.official_domain AS src_official_domain,
                   s.url AS src_url
            FROM classifications cl
            JOIN candidates c ON c.candidate_id = cl.candidate_id
            LEFT JOIN sources s ON s.source_id = c.source_id
            WHERE cl.prompt_version LIKE '%pass2_v2%'
              AND cl.pass2_json IS NOT NULL
            ORDER BY c.candidate_id
            """
        )
        out: list[dict] = []
        for r in rows:
            try:
                p1 = json.loads(r["pass1_json"]) if r["pass1_json"] else {}
            except (ValueError, TypeError):
                p1 = {}
            try:
                p2 = json.loads(r["pass2_json"]) if r["pass2_json"] else {}
            except (ValueError, TypeError):
                p2 = {}
            if not isinstance(p2, dict):
                continue
            if p2.get("ok") is not True or not p2.get("extracted"):
                continue
            verdict = None
            if isinstance(p1, dict):
                rj = p1.get("raw_json")
                if isinstance(rj, dict):
                    verdict = rj.get("pipeline_verdict")
            if isinstance(verdict, dict) and verdict.get("passed") is False:
                continue
            out.append({
                "candidate": {
                    "candidate_id": r["candidate_id"],
                    "url": r["url"],
                    "canonical_url": r["canonical_url"],
                    "title": r["title"],
                    "language": r["language"],
                },
                "source": {
                    "source_id": r["src_id"],
                    "tier": r["src_tier"],
                    "language": r["src_language"],
                    "source_language": r["src_language"],
                    "state_controlled": r["src_state"],
                    "official_domain": r["src_official_domain"],
                    "url": r["src_url"],
                },
                "pass1": p1 if isinstance(p1, dict) else {},
                "pass2": p2,
                "prompt_version": r["prompt_version"],
            })
        return out
        # -- review app read helpers (read-only) -----------------------------

    def list_events_with_source(self) -> list[dict]:
        """Every event plus its source name/tier/url and the candidate's
        fetched-text path. Read-only."""
        rows = self.query(
            "SELECT e.*, c.text_path AS text_path, "
            "c.language AS candidate_language, "
            "s.name AS source_name, s.tier AS source_tier, "
            "s.url AS source_url "
            "FROM events e "
            "LEFT JOIN candidates c ON c.candidate_id = e.candidate_id "
            "LEFT JOIN sources s ON s.source_id = c.source_id "
            "ORDER BY e.event_id"
        )
        return [dict(r) for r in rows]

    def list_audit_log(self, event_id) -> list[dict]:
        """Audit rows for one event, oldest first. Read-only."""
        rows = self.query(
            "SELECT field, old_value, new_value, changed_at, changed_by "
            "FROM audit_log WHERE event_id = ? ORDER BY id",
            [event_id],
        )
        return [dict(r) for r in rows]

# ---------------------------------------------------------------------------
# Tier application (Task 3)
# ---------------------------------------------------------------------------

def _match_override(overrides: list[dict], name: str, url: str) -> dict | None:
    """Return the first override whose `name` (substring) or `domain` matches."""
    name_lower = (name or "").lower()
    url_lower = (url or "").lower()
    for ov in overrides or []:
        key = ov.get("name")
        if key and key.lower() in name_lower:
            return ov
        key = ov.get("domain")
        if key and key.lower() in url_lower:
            return ov
    return None


def proposed_tier_for_source(row: dict, rules: dict) -> tuple[str | None, str]:
    """Return (proposed_tier, source_kind) for one source row.

    source_kind is one of: 'existing' (tier already set), 'override',
    'type', 'unmapped'. Only 'unmapped' returns (None, 'unmapped').
    """
    current = (row.get("tier") or "").strip() if row.get("tier") is not None else ""
    if current:
        return current, "existing"
    ov = _match_override(rules.get("overrides") or [], row.get("name") or "", row.get("url") or "")
    if ov and ov.get("tier") is not None:
        return str(ov["tier"]), "override"
    type_map = rules.get("type_tiers") or {}
    otype = row.get("type") or ""
    if otype in type_map and type_map[otype] is not None:
        return str(type_map[otype]), "type"
    return None, "unmapped"


def apply_tiers(database: Database, rules: dict, dry_run: bool = False) -> dict:
    """Apply tier rules to sources where tier IS NULL.

    Never overwrites a non-NULL tier. Sets state_controlled only where an
    override says so. Idempotent. Returns counts and the list left NULL.
    """
    rows = database.query(
        "SELECT source_id, name, country, type, tier, url, official_domain "
        "FROM sources WHERE tier IS NULL OR TRIM(tier) = '' ORDER BY source_id"
    )
    overrides = rules.get("overrides") or []
    plans: list[dict] = []
    left_null: list[dict] = []
    for row in rows:
        proposed, _kind = proposed_tier_for_source(dict(row), rules)
        if proposed is None:
            left_null.append({
                "source_id": row["source_id"],
                "name": row["name"],
                "country": row["country"],
                "type": row["type"],
            })
            continue
        ov = _match_override(overrides, row["name"] or "", row["url"] or "")
        state_controlled = None
        if ov is not None and ov.get("state_controlled") is not None:
            state_controlled = int(ov["state_controlled"])
        plans.append({
            "source_id": row["source_id"],
            "tier": proposed,
            "state_controlled": state_controlled,
        })

    if dry_run:
        return {
            "updated": 0,
            "would_update": len(plans),
            "left_null": left_null,
            "total": len(rows),
        }

    for p in plans:
        values = {"tier": p["tier"]}
        if p["state_controlled"] is not None:
            values["state_controlled"] = p["state_controlled"]
        database.update("sources", {"source_id": p["source_id"]}, values)
    return {"updated": len(plans), "left_null": left_null, "total": len(rows)}