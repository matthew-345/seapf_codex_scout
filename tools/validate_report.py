"""Read-only validator report over real classified candidates.

Never writes to the database or the filesystem. Uses only the read helpers
on scout.db.Database and the pure API in scout.validate.

Usage:
    python tools/validate_report.py
    python tools/validate_report.py --limit 50
    python tools/validate_report.py --code H3
    python tools/validate_report.py --all-codes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database  # noqa: E402
from scout.validate import (  # noqa: E402
    load_validation_config,
    validate_row,
)
from scout.validate_adapter import row_from_classification  # noqa: E402
from scout.validation_context import (  # noqa: E402
    build_context_from_sources as _build_context,
    _load_yaml,
    _bare_host_from_url,
    _clean_domain,
)

def _no_tier_summary(db):
    """Return 'Sources with no tier: N of M' for the top of the report."""
    total = db.query("SELECT COUNT(*) AS c FROM sources")[0]["c"]
    no_tier = db.query(
        "SELECT COUNT(*) AS c FROM sources WHERE tier IS NULL OR TRIM(tier) = ''"
    )[0]["c"]
    return f"Sources with no tier: {no_tier} of {total}"

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None,
                    help="Path to codex.db (default: data/codex.db)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--code", default=None,
                    help="Show examples for a single rule code (e.g. H3)")
    ap.add_argument("--all-codes", action="store_true",
                    help="Show all example rows (same as default, kept for parity with the spec)")
    args = ap.parse_args(argv)

    config = load_validation_config()
    field_map = config.get("field_map") or {}

    db_kwargs = {"db_path": args.db} if args.db else {}
    with Database(**db_kwargs) as db:
        print(_no_tier_summary(db))
        print()
        sources = db.list_sources_for_context()
        context, stats = _build_context(sources)
        records = db.list_validation_rows()

    if args.limit is not None:
        records = records[:args.limit]

    total = len(records)
    blocked = 0
    clean = 0
    hard_counts = {}
    soft_counts = {}
    examples = []

    for rec in records:
        row = row_from_classification(
            rec["candidate"], rec["pass1"], rec["pass2"],
            rec["source"], field_map,
        )
        res = validate_row(row, context, config=config)
        if res["blocked"]:
            blocked += 1
        else:
            clean += 1
        for f in res["hard_failures"]:
            hard_counts[f["code"]] = hard_counts.get(f["code"], 0) + 1
        for f in res["soft_flags"]:
            soft_counts[f["code"]] = soft_counts.get(f["code"], 0) + 1
        codes = [f["code"] for f in res["hard_failures"]] + [
            f["code"] for f in res["soft_flags"]
        ]
        title = row.get("policy_title") or rec["candidate"].get("title") or ""
        examples.append({
            "candidate_id": rec["candidate"].get("candidate_id"),
            "title": str(title)[:70],
            "codes": codes,
            "blocked": res["blocked"],
        })

    print(f"Total rows:    {total}")
    print(f"Blocked:       {blocked}")
    print(f"Clean:         {clean}")
    print(
        f"Official domains: {stats['official_count']}  "
        f"(tier 1/2 url fallback used: {stats['fallback_count']})"
    )
    print(f"News domains (tier 3): {stats['news_count']}")
    if stats["tier_null_count"]:
        print(
            f"NOTE: {stats['tier_null_count']}/{stats['source_count']} sources "
            "have NULL tier. Those URLs were treated as potentially-official "
            "so the validator still checks the host against the registry."
        )
    if total == 0:
        print()
        print(
            "No pass2_v2 classifications yet. The report is empty because "
            "nothing has been classified with the v2 prompts."
        )
    print()
    print("Hard failures per code:")
    if hard_counts:
        for code in sorted(hard_counts):
            print(f"  {code}: {hard_counts[code]}")
    else:
        print("  (none)")
    print()
    print("Soft flags per code:")
    if soft_counts:
        for code in sorted(soft_counts):
            print(f"  {code}: {soft_counts[code]}")
    else:
        print("  (none)")
    print()

    if args.code:
        selected = [e for e in examples if args.code in e["codes"]][:10]
        label = f"Examples ({args.code})"
    else:
        selected = examples[:10]
        label = "Examples"

    if selected:
        print(label + ":")
        for e in selected:
            marker = "BLOCKED" if e["blocked"] else "clean  "
            print(
                f"  {marker} #{e['candidate_id']:>6}  "
                f"{e['title']!r}  codes={e['codes']}"
            )
    else:
        print("No examples to show.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# ADD near the other module-level helpers (after _clean_domain):