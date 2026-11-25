"""Run one Codex Scout discovery pass from the command line.

Usage:
    python tools/run_scout.py
    python tools/run_scout.py --until-complete --max-runs 5
    python tools/run_scout.py --plan-only
    python tools/run_scout.py --inbox data/url_inbox.txt
    python tools/run_scout.py --state-dir data/page_state
    python tools/run_scout.py --today 2026-11-16
    python tools/run_scout.py --json

Exit codes:
    0   run finished, no errors recorded
    1   run finished, but at least one run's errors list is non-empty
    2   could not start a run (import error, missing config, DB unavailable)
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
    print("")

    totals = summary.totals
    print("  TOTALS")
    print("  ------")
    print(f"    Found (raw candidates):     {totals.get('found', 0)}")
    print(f"    New (prefilter kept):       {totals.get('new', 0)}")
    print(f"    Filtered (dropped):         {totals.get('filtered', 0)}")
    print(f"    Undated cap exceeded:       {totals.get('undated_cap_exceeded', 0)}")
    print(f"    Kept undated (Tier 1):      {totals.get('kept_undated', 0)}")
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


def _print_sweep_report(summary: "pipeline.RunSummary") -> None:
    sweep = getattr(summary, "sweep", None)
    if not sweep:
        return
    print("=" * 72)
    if sweep.get("complete"):
        print(f"  SWEEP {sweep['sweep_id']} (registry): COMPLETE")
    else:
        print(
            f"  SWEEP {sweep['sweep_id']} (registry): "
            f"INCOMPLETE: {sweep['countries_done']} of "
            f"{sweep['countries_total']} countries done"
        )
    print("=" * 72)
    print(f"  {'Country':<22} {'Status':<12} {'Attempted':<11} Units")
    print(f"  {'-'*22} {'-'*12} {'-'*11} -----")
    for c in sweep.get("countries", []):
        attempted = f"{c['sources_attempted']}/{c['sources_total']}"
        print(
            f"  {c['country']:<22} {c['status']:<12} {attempted:<11} "
            f"{c['units_spent']}"
        )
    print("")
    print(
        f"  Budget: {sweep['budget_used']} / {sweep['budget_max']} "
        "for this run"
    )
    if sweep.get("unfinished"):
        print(f"  WARNING: still not done: {', '.join(sweep['unfinished'])}")
    print("=" * 72)
    print("")


def _print_plan(plan: dict) -> None:
    print("")
    print("=" * 72)
    print("  SWEEP PLAN (registry)  --  no network, no writes")
    print("=" * 72)
    sweep_id = plan.get("sweep_id")
    print(f"  Sweep:   {sweep_id if sweep_id is not None else '(new run)'}")
    print(f"  Budget:  {plan['budget_max']} units; min "
          f"{plan['min_units_per_country']} per country")
    print(f"  Countries: {len(plan['countries'])}")
    print("")
    print(f"  {'#':<3} {'Country':<22} {'Automated':<10} {'Total':<6} Allowance")
    print(f"  {'-'*3} {'-'*22} {'-'*10} {'-'*6} ---------")
    for i, c in enumerate(plan["countries"], 1):
        print(
            f"  {i:<3} {c['country']:<22} {c['automated_sources']:<10} "
            f"{c['total_sources']:<6} {c['allowance']}"
        )
    print("=" * 72)
    print("")


def _write_last_run(summary: "pipeline.RunSummary") -> Path:
    LAST_RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **summary.to_dict(),
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }
    LAST_RUN_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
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
    parser.add_argument("--inbox", type=Path, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--today", type=_parse_date, default=None,
                        help="Testing only; do not use in production.")
    parser.add_argument("--json", action="store_true",
                        help="Print summary JSON instead of plain text.")
    parser.add_argument("--until-complete", action="store_true",
                        help="Repeat runs until the sweep closes or "
                             "--max-runs is reached.")
    parser.add_argument("--max-runs", type=int, default=5,
                        help="Maximum number of runs under --until-complete "
                             "(default: 5).")
    parser.add_argument("--plan-only", action="store_true",
                        help="Print the sweep plan and exit. No network, "
                             "no database writes.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.plan_only:
        try:
            plan = pipeline.plan_sweep()
        except Exception as exc:
            log.exception("plan_sweep failed")
            print(f"ERROR: could not plan sweep: {exc}", file=sys.stderr)
            return 2
        _print_plan(plan)
        return 0

    summaries: list["pipeline.RunSummary"] = []
    try:
        max_runs = max(1, int(args.max_runs)) if args.until_complete else 1
        for i in range(max_runs):
            summary = pipeline.run_scout(
                inbox_path=args.inbox,
                state_dir=args.state_dir,
                today=args.today,
            )
            summaries.append(summary)
            if not args.json:
                _print_summary(summary)
                _print_sweep_report(summary)

            if not args.until_complete:
                break
            if summary.sweep and summary.sweep.get("complete"):
                break
            if i == max_runs - 1:
                print(
                    f"\nStopped: --max-runs ({max_runs}) reached; "
                    "sweep still incomplete."
                )
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 2
    except Exception as exc:
        log.exception("run_scout failed to start")
        print(f"ERROR: could not run scout: {exc}", file=sys.stderr)
        return 2

    if not summaries:
        return 2
    last = summaries[-1]

    try:
        path = _write_last_run(last)
        if not args.json:
            print(f"(Last run summary written to {path})")
    except Exception as exc:
        log.warning("Could not write %s: %s", LAST_RUN_PATH, exc)

    if args.json:
        if len(summaries) == 1:
            print(json.dumps(last.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(json.dumps(
                [s.to_dict() for s in summaries],
                ensure_ascii=False, indent=2,
            ))

    return 1 if any(s.errors for s in summaries) else 0


if __name__ == "__main__":
    raise SystemExit(main())