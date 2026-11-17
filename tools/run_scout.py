"""Run one Codex Scout discovery pass from the command line.

Usage:
    python tools/run_scout.py
    python tools/run_scout.py --inbox data/url_inbox.txt
    python tools/run_scout.py --state-dir data/page_state
    python tools/run_scout.py --today 2026-11-16        # for testing only
    python tools/run_scout.py --json                    # machine-readable summary

What it does:
    Calls scout.pipeline.run_scout() once. The pipeline handles everything:
    backlog drain, per-source discovery, inbox, prefilter, fetch. This
    script only prints the run summary and writes it to data/last_run.json
    so the Streamlit "Run" page can show the last run without a DB query.

Exit codes:
    0   run finished, no errors recorded
    1   run finished, but the run's errors list is non-empty
    2   could not start a run (import error, missing config, DB unavailable)

The script never makes HTTP requests of its own; all fetching happens
inside scout.pipeline via scout.fetch.fetch. It never imports sqlite3;
all DB access is via scout.db.Database.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout import pipeline  # noqa: E402
from scout.log import get_logger  # noqa: E402

log = get_logger("tools.run_scout")

LAST_RUN_PATH = REPO_ROOT / "data" / "last_run.json"


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_summary(summary: "pipeline.RunSummary") -> None:
    print("")
    print("=" * 72)
    print(f"  RUN {summary.run_id}")
    print("=" * 72)
    print(f"  Started:  {summary.started_at}")
    print(f"  Finished: {summary.finished_at}")
    print(f"  Learning mode: {'on' if summary.learning_mode else 'off'}")
    print("")
    print(f"  Budget: {summary.budget_used} / {summary.budget_max} units")
    if summary.budget_exhausted_during:
        print(f"  ** Budget exhausted during {summary.budget_exhausted_during}. **")
        print(
            "  Remaining work will be finished on the next run "
            "(backlog drain)."
        )
    print("")

    totals = summary.totals
    print("  TOTALS")
    print("  ------")
    print(f"    Found (raw candidates):     {totals.get('found', 0)}")
    print(f"    New (prefilter kept):       {totals.get('new', 0)}")
    print(f"    Filtered (dropped):         {totals.get('filtered', 0)}")
    print(f"    Fetched (text saved):       {totals.get('fetched', 0)}")
    print(f"    Failed (fetch errors):      {totals.get('failed', 0)}")
    print("")

    inbox = summary.counts.get("inbox", {})
    if inbox:
        print("  INBOX")
        print("  -----")
        print(f"    Health: {inbox.get('health', 'n/a')}")
        print(f"    Found:  {inbox.get('found', 0)}")
        print(f"    Fetched: {inbox.get('fetched', 0)}")
        print("")

    per_source = summary.counts.get("per_source", {})
    by_health: dict[str, int] = {}
    by_skip: dict[str, int] = {}
    for sid, counts in per_source.items():
        if "health" in counts:
            by_health[counts["health"]] = by_health.get(counts["health"], 0) + 1
        if "skip_reason" in counts:
            key = counts["skip_reason"]
            by_skip[key] = by_skip.get(key, 0) + 1

    if by_health:
        print("  SOURCE HEALTH")
        print("  -------------")
        for health, n in sorted(by_health.items()):
            print(f"    {health:<15} {n} source(s)")
        print("")

    if by_skip:
        print("  SOURCES SKIPPED")
        print("  ---------------")
        for reason, n in sorted(by_skip.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"    {n:>3}  {reason}")
        print("")

    if summary.errors:
        print("  ERRORS")
        print("  ------")
        for err in summary.errors:
            print(f"    - {err}")
        print("")

    print("=" * 72)
    print("")


def _write_last_run(summary: "pipeline.RunSummary") -> Path:
    LAST_RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **summary.to_dict(),
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }
    LAST_RUN_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return LAST_RUN_PATH


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid date {value!r}; expected YYYY-MM-DD"
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one Codex Scout discovery pass.",
    )
    parser.add_argument(
        "--inbox",
        type=Path,
        default=None,
        help=(
            "Path to the URL inbox file "
            "(default: data/url_inbox.txt, or URL_INBOX_PATH from .env)."
        ),
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=(
            "Directory for page-change state files "
            "(default: data/page_state, or PAGE_STATE_DIR from .env)."
        ),
    )
    parser.add_argument(
        "--today",
        type=_parse_date,
        default=None,
        help=(
            "Override today's date for the lookback window. "
            "Testing only; do not use in production."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print the full run summary as JSON instead of the plain-English "
            "report. Written to data/last_run.json in both modes."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = pipeline.run_scout(
            inbox_path=args.inbox,
            state_dir=args.state_dir,
            today=args.today,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 2
    except Exception as exc:
        log.exception("run_scout failed to start")
        print(f"ERROR: could not run scout: {exc}", file=sys.stderr)
        return 2

    try:
        path = _write_last_run(summary)
        if not args.json:
            print(f"(Last run summary written to {path})")
    except Exception as exc:
        log.warning("Could not write %s: %s", LAST_RUN_PATH, exc)

    if args.json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_summary(summary)

    if summary.errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())