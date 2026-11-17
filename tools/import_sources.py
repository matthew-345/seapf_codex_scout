"""Import sources from config/sources_raw.csv into the database.

Usage:
    python tools/import_sources.py
    python tools/import_sources.py --from-export

`--from-export` reads edits back from data/sources_export.csv (tier,
tier_confirmed, method, feed_url, frequency, state_controlled, notes,
language). This is how RSS feeds are added by hand: paste feed URLs into
the feed_url column, set method to rss, and re-import with --from-export.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout import db, registry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import Codex Scout sources from CSV."
    )
    parser.add_argument(
        "--from-export",
        action="store_true",
        help="Re-import hand edits from data/sources_export.csv.",
    )
    args = parser.parse_args(argv)

    if args.from_export:
        export_path = REPO_ROOT / "data" / "sources_export.csv"
        if not export_path.exists():
            print(f"ERROR: No export file at {export_path}.")
            print("Run: python tools/export_sources.py first.")
            return 1
        with db.Database() as database:
            summary = registry.import_sources(export_path, database, from_export=True)
        print(
            f"Export re-import complete: "
            f"{summary.get('updated', 0)} updated, "
            f"{summary.get('skipped', 0)} skipped."
        )
        return 0

    csv_path = REPO_ROOT / "config" / "sources_raw.csv"
    if not csv_path.exists():
        print(f"ERROR: No source CSV at {csv_path}.")
        print("Place your sources_raw.csv there and try again.")
        return 1

    with db.Database() as database:
        summary = registry.import_sources(csv_path, database, from_export=False)
        report = summary["report"]

    report_path = REPO_ROOT / "data" / "import_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"(Report saved to {report_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())