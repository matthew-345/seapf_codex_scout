"""Audit the source registry for reachability, feeds and sitemaps.

Usage:
    python tools/audit_sources.py
    python tools/audit_sources.py --limit 20
    python tools/audit_sources.py --country "Malaysia"
    python tools/audit_sources.py --only-unaudited
    python tools/audit_sources.py --workers 6

Writes:
    data/audit_report.csv
    data/unreachable_sources.csv

Resumable: errored sources are NOT marked audited, so a re-run retries them.
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout import audit as scout_audit  # noqa: E402
from scout import db  # noqa: E402
from scout.log import get_logger  # noqa: E402

log = get_logger("audit_cli")

DATA_DIR = REPO_ROOT / "data"
AUDIT_REPORT_PATH = DATA_DIR / "audit_report.csv"
UNREACHABLE_PATH = DATA_DIR / "unreachable_sources.csv"

REPORT_COLUMNS = [
    "source_id",
    "name",
    "country",
    "url",
    "robots_status",
    "http_status",
    "final_url",
    "health",
    "has_rss",
    "has_sitemap",
    "sitemap_url",
    "feed_url",
    "method",
    "audit_notes",
    "last_audited",
]

UNREACHABLE_COLUMNS = [
    "source_id",
    "name",
    "country",
    "url",
    "health",
    "last_audited",
]


def _select_sources(database: db.Database, args) -> list[dict]:
    sql = (
        "SELECT * FROM sources "
        "WHERE url IS NOT NULL AND TRIM(url) != '' "
        "AND is_duplicate_of IS NULL "
        "AND (flags IS NULL OR flags NOT LIKE '%out_of_scope%')"
    )
    params: list = []
    if args.country:
        sql += " AND country = ?"
        params.append(args.country)
    if args.only_unaudited:
        sql += " AND (last_audited IS NULL OR TRIM(last_audited) = '')"
    sql += " ORDER BY source_id ASC"
    if args.limit:
        sql += f" LIMIT {int(args.limit)}"
    rows = database.query(sql, params)
    return [dict(r) for r in rows]


def _audit_one(source: dict, rate_limiter: scout_audit.HostRateLimiter) -> dict | None:
    try:
        return scout_audit.audit_source(
            url=source["url"],
            current_method=source.get("method"),
            current_feed_url=source.get("feed_url"),
            current_audit_notes=source.get("audit_notes"),
            rate_limiter=rate_limiter,
        )
    except Exception as exc:  # never crash the whole run
        log.exception("Audit raised for source_id=%s", source.get("source_id"))
        print(f"  [ERROR] {source.get('name')}: {exc}")
        return None


def _write_reports(results: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_REPORT_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(REPORT_COLUMNS)
        for row in results:
            writer.writerow(["" if row.get(c) is None else row.get(c) for c in REPORT_COLUMNS])
    with UNREACHABLE_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(UNREACHABLE_COLUMNS)
        for row in results:
            if row.get("health") in ("unreachable", "blocked", "error"):
                writer.writerow(
                    ["" if row.get(c) is None else row.get(c) for c in UNREACHABLE_COLUMNS]
                )


def _print_summary(results: list[dict]) -> None:
    total = len(results)
    rss = sum(1 for r in results if r.get("has_rss") == 1)
    sitemap_only = sum(
        1 for r in results if r.get("has_rss") != 1 and r.get("has_sitemap") == 1
    )
    neither = sum(
        1 for r in results
        if r.get("has_rss") != 1
        and r.get("has_sitemap") != 1
        and r.get("health") in ("ok", "redirected", "slow")
    )
    unreachable = sum(1 for r in results if r.get("health") == "unreachable")
    blocked = sum(1 for r in results if r.get("health") == "blocked")
    errored = sum(1 for r in results if r.get("health") == "error")

    print("")
    print("AUDIT SUMMARY")
    print("-------------")
    print(f"  Audited: {total}")
    print(f"  Has RSS: {rss}")
    print(f"  Sitemap only (no RSS): {sitemap_only}")
    print(f"  Reachable but neither RSS nor sitemap: {neither}")
    print(f"  Unreachable: {unreachable}")
    print(f"  Blocked by robots.txt: {blocked}")
    if errored:
        print(f"  Errored: {errored}")
    print("")
    print(f"  Full report: {AUDIT_REPORT_PATH}")
    print(f"  Unreachable/blocked: {UNREACHABLE_PATH}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Codex Scout sources for reachability, RSS, sitemaps."
    )
    parser.add_argument("--limit", type=int, default=None, help="Max sources.")
    parser.add_argument("--country", type=str, default=None, help="Exact Codex country name.")
    parser.add_argument(
        "--only-unaudited",
        action="store_true",
        help="Only sources with no last_audited timestamp.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel workers (default 4, max 8). One req/sec per host still enforced.",
    )
    args = parser.parse_args(argv)

    workers = min(max(1, args.workers), 8)

    with db.Database() as database:
        sources = _select_sources(database, args)
        if not sources:
            print("No sources match the filters. Nothing to audit.")
            return 0

        print(f"Auditing {len(sources)} source(s) with {workers} worker(s)...")
        rate_limiter = scout_audit.HostRateLimiter(min_interval=1.0)
        results: list[dict] = []

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_audit_one, src, rate_limiter): src for src in sources
            }
            for future in as_completed(futures):
                source = futures[future]
                result = future.result()
                if result is None:
                    # Errors are not written back, so re-runs retry them.
                    continue

                database.update(
                    "sources",
                    {"source_id": source["source_id"]},
                    {
                        "robots_status": result["robots_status"],
                        "health": result["health"],
                        "http_status": result["http_status"],
                        "final_url": result["final_url"],
                        "has_rss": result["has_rss"],
                        "has_sitemap": result["has_sitemap"],
                        "sitemap_url": result["sitemap_url"],
                        "feed_url": result["feed_url"],
                        "method": result["method"],
                        "audit_notes": result["audit_notes"],
                        "last_audited": result["last_audited"],
                        "last_checked": result["last_checked"],
                    },
                )
                merged = {**source, **result}
                results.append(merged)
                print(
                    f"  [{result['health']:<11}] "
                    f"{source['name']}  "
                    f"(robots={result['robots_status']}, "
                    f"rss={result['has_rss']}, "
                    f"sitemap={result['has_sitemap']})"
                )

    _write_reports(results)
    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())