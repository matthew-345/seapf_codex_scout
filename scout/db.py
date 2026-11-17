"""SQLite database layer for Codex Scout.

Only this module may import sqlite3. If SQLite is ever swapped for Supabase,
callers keep using Database insert/update/get/query and nothing else changes.
"""
from __future__ import annotations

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
        "events",
        "event_sources",
        "audit_log",
        "export_batches",
        "legacy_rows",
        "domain_suggestions",
    }
)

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

MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "initial schema", _INITIAL_SCHEMA_SQL),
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