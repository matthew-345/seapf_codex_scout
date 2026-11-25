"""Create events from classified candidates in the real DB.

Usage:
    python tools/build_events.py

Creates only. Does not export, does not approve, does not reject.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database  # noqa: E402
from scout.events import create_events_from_classifications  # noqa: E402


def _hard_codes(validation_flags) -> str:
    if not validation_flags:
        return ""
    try:
        data = json.loads(validation_flags)
    except (ValueError, TypeError):
        return ""
    codes = []
    for f in data.get("hard_failures") or []:
        c = f.get("code")
        if c and c not in codes:
            codes.append(c)
    return ",".join(codes)


def main() -> int:
    with Database() as db:
        result = create_events_from_classifications(db)

        events = db.query(
            "SELECT event_id, status, confidence, validation_flags, policy_title "
            "FROM events ORDER BY event_id"
        )

    skipped = result.get("skipped_with_reason") or []
    blocked = sum(1 for s in skipped if s.get("reason") != "")
    needs_official = sum(
        1 for e in events if e["status"] == "needs_official_source"
    )

    print(
        f"created={result['created']} "
        f"already_existed={result['already_existed']} "
        f"blocked={blocked} "
        f"needs_official_source={needs_official}"
    )
    for e in events:
        codes = _hard_codes(e["validation_flags"])
        title = (e["policy_title"] or "")[:70]
        print(
            f"{e['event_id']} {e['status']} {e['confidence']} "
            f"{codes} {title}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())