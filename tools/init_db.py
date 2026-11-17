"""Create the Codex Scout database and list its tables in plain English."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout import db  # noqa: E402


def main() -> int:
    with db.Database() as database:
        path = database.path
        rows = database.query(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
    print(f"Database ready at: {path}")
    print("Tables:")
    for row in rows:
        print(f"  - {row['name']}")
    print("")
    print(
        "If you see all 10 app tables plus 'schema_migrations', "
        "the database is ready."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())