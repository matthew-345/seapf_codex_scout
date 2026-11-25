#!/usr/bin/env python3
"""Apply tier rules to sources with NULL tier.

Default: DRY RUN. Pass --apply to write.
Backs up data/codex.db to data/codex.db.bak-before-tiers before writing.
Refuses to run --apply if the backup already exists.
"""
from __future__ import annotations
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.config import REPO_ROOT, _load_yaml  # noqa: E402
from scout.db import (  # noqa: E402
    Database,
    apply_tiers,
    proposed_tier_for_source,
    _match_override,
)

RULES_PATH = REPO_ROOT / "config" / "tier_rules.yaml"
DEFAULT_DB = REPO_ROOT / "data" / "codex.db"
BACKUP = REPO_ROOT / "data" / "codex.db.bak-before-tiers"


def _load_rules() -> dict:
    return _load_yaml(RULES_PATH) or {}


def _do_backup(db_path: Path, backup_path: Path) -> bool:
    """Copy db_path to backup_path. Return True if done, False if refused."""
    if backup_path.exists():
        return False
    shutil.copy2(db_path, backup_path)
    return True


def _print_summary(db: Database, rules: dict) -> None:
    rows = db.query(
        "SELECT source_id, name, country, type, tier, url FROM sources ORDER BY source_id"
    )
    by_tier: dict[str, list] = {}
    left_null: list = []
    for r in rows:
        proposed, _kind = proposed_tier_for_source(dict(r), rules)
        if proposed is None:
            left_null.append(r)
        else:
            by_tier.setdefault(proposed, []).append(r)

    print("\nGROUPED BY TIER:")
    for t in sorted(by_tier.keys()):
        items = by_tier[t]
        print(f"  Tier {t} ({len(items)}):")
        for r in items:
            print(f"    [{r['source_id']}] {r['name']} | {r['country']} | {r['type']}")
    print(f"\nLEFT NULL — editor must decide ({len(left_null)}):")
    for r in left_null:
        print(f"  [{r['source_id']}] {r['name']} | {r['country']} | {r['type']}")


def _print_empty_domains(db: Database, rules: dict) -> None:
    rows = db.query(
        "SELECT source_id, name, url, tier, official_domain, type FROM sources ORDER BY source_id"
    )
    shown = []
    for r in rows:
        proposed, _kind = proposed_tier_for_source(dict(r), rules)
        if proposed not in ("1", "2"):
            continue
        if (r["official_domain"] or "").strip():
            continue
        shown.append(r)
    print(f"\nTIER 1/2 SOURCES WITH EMPTY official_domain ({len(shown)}):")
    for r in shown:
        print(f"  [{r['source_id']}] {r['name']} | url={r['url'] or '(none)'}")


def _print_unmatched_overrides(db: Database, rules: dict) -> None:
    overrides = rules.get("overrides") or []
    pairs = [(r["name"] or "", r["url"] or "") for r in db.query("SELECT name, url FROM sources")]
    unmatched = []
    for ov in overrides:
        if not any(_match_override([ov], n, u) for n, u in pairs):
            unmatched.append(ov)
    if unmatched:
        print(f"\nUNMATCHED OVERRIDES — please verify ({len(unmatched)}):")
        for ov in unmatched:
            print(f"  {ov}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="Apply changes (default: dry run).")
    args = parser.parse_args()

    rules = _load_rules()
    if not rules:
        print(f"No rules found in {RULES_PATH}")
        return 1

    if args.apply:
        if not _do_backup(DEFAULT_DB, BACKUP):
            print(f"REFUSING: backup already exists at {BACKUP}")
            print("Rename or delete it first, then re-run.")
            return 1
        print(f"Backed up: {BACKUP}")
        result = apply_tiers(Database(), rules, dry_run=False)
        print(f"Applied. Updated {result['updated']} of {result['total']} NULL-tier sources.")
    else:
        result = apply_tiers(Database(), rules, dry_run=True)
        print(f"DRY RUN — nothing written. "
              f"Would update {result['would_update']} of {result['total']} NULL-tier sources.")

    db = Database()
    _print_summary(db, rules)
    _print_empty_domains(db, rules)
    _print_unmatched_overrides(db, rules)
    return 0


if __name__ == "__main__":
    sys.exit(main())