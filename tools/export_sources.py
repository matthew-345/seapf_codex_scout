"""Export the full sources table to data/sources_export.csv for editing.

Usage:
    python tools/export_sources.py

After editing (tier, tier_confirmed, method, feed_url, frequency,
state_controlled, notes, language), re-import with:

    python tools/import_sources.py --from-export
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout import db  # noqa: E402

EXPORT_COLUMNS: list[str] = [
    "source_id",
    "name",
    "country",
    "country_raw",
    "type",
    "source_type_raw",
    "tier",
    "tier_suggested",
    "tier_confirmed",
    "language",
    "url",
    "official_domain",
    "method",
    "feed_url",
    "frequency",
    "state_controlled",
    "last_checked",
    "health",
    "flags",
    "http_status",
    "final_url",
    "robots_status",
    "has_rss",
    "has_sitemap",
    "sitemap_url",
    "audit_notes",
    "last_audited",
    "is_duplicate_of",
    "notes",
]


def main(argv: list[str] | None = None) -> int:
    with db.Database() as database:
        rows = database.query(
            f"SELECT {', '.join(EXPORT_COLUMNS)} FROM sources ORDER BY source_id ASC"
        )

    out_path = REPO_ROOT / "data" / "sources_export.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(EXPORT_COLUMNS)
        for row in rows:
            writer.writerow(
                ["" if row[c] is None else row[c] for c in EXPORT_COLUMNS]
            )
    print(f"Exported {len(rows)} source(s) to {out_path}")
    print(
        "Edit tier, tier_confirmed, method, feed_url, frequency, "
        "state_controlled, notes, language, then run:\n"
        "    python tools/import_sources.py --from-export"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())