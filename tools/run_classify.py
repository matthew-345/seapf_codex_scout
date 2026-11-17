"""tools/run_classify.py

Runs Pass 1 (classify) then Pass 2 (extract) on candidates at stage
'fetched'. Writes results to the classifications table, moves candidates
to stage 'classified'.

Dry-run: uses the mock provider, writes nothing to real tables.

Safety: mock provider is only allowed with --dry-run. Writing mock results
to the real table would poison it. Use --provider deepseek for real runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout.classify import classify_candidate  # noqa: E402
from scout.config import (  # noqa: E402
    get_llm_config,
    get_prompts,
    get_rubrics,
    get_schema,
    get_settings,
    get_validation,
)
from scout.db import Database  # noqa: E402
from scout.extract import ExtractResult, extract_candidate  # noqa: E402
from scout.llm import (  # noqa: E402
    BudgetExceeded,
    LLMConfigError,
    LLMError,
    LLMNotConfigured,
    get_provider,
)
from scout.log import get_logger  # noqa: E402

logger = get_logger(__name__)

PASS1_PROMPT = "pass1_v1"
PASS2_PROMPT = "pass2_v1"


def _prompt_version_json() -> str:
    return json.dumps(
        {"pass1": PASS1_PROMPT, "pass2": PASS2_PROMPT}, sort_keys=True
    )


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_text(text_path: Optional[str]) -> Optional[str]:
    if not text_path:
        return None
    p = Path(text_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        logger.warning("Text file missing: %s", p)
        return None
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Cannot read %s: %s", p, exc)
        return None


def _select_candidates(
    db: Database, *, limit: Optional[int], candidate_id: Optional[int]
) -> list:
    base_sql = """
        SELECT c.*,
               s.country AS src_country,
               s.tier AS src_tier,
               s.state_controlled AS src_state_controlled,
               s.language AS src_language
        FROM candidates c
        LEFT JOIN sources s ON c.source_id = s.source_id
    """
    if candidate_id is not None:
        rows = db.query(
            base_sql + " WHERE c.candidate_id = ?", [candidate_id]
        )
    else:
        rows = db.query(
            base_sql
            + " WHERE c.stage = 'fetched' AND c.text_path IS NOT NULL"
            + " ORDER BY c.candidate_id"
        )
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def _existing_classification(db: Database, candidate_id: int):
    return db.get("classifications", {"candidate_id": candidate_id})


def _update_candidate_stage(db: Database, candidate_id: int) -> None:
    db.update(
        "candidates",
        {"candidate_id": candidate_id},
        {"stage": "classified"},
    )


def _write_classification(
    db: Database,
    *,
    candidate_id: int,
    pass1_dict: dict,
    pass2_dict: Optional[dict],
    model: str,
    prompt_version: str,
) -> str:
    payload = {
        "candidate_id": candidate_id,
        "pass1_json": json.dumps(pass1_dict, ensure_ascii=False),
        "pass2_json": (
            json.dumps(pass2_dict, ensure_ascii=False)
            if pass2_dict is not None
            else None
        ),
        "model": model,
        "prompt_version": prompt_version,
        "created_at": _utcnow_iso(),
    }
    existing = _existing_classification(db, candidate_id)
    if existing is not None:
        db.update(
            "classifications", {"candidate_id": candidate_id}, payload
        )
        return "overwritten"
    db.insert("classifications", payload)
    return "inserted"


def _format_report(stats: dict, *, dry_run: bool, remaining: int) -> str:
    lines: list[str] = []
    head = "DRY RUN (mock provider, no data written)" if dry_run else "RUN"
    lines.append(f"=== {head} ===")
    lines.append(f"Processed: {stats['processed']}")
    note = " (dry-run, not written)" if dry_run else ""
    lines.append(f"Inserted classifications{note}: {stats['inserted']}")
    lines.append(f"Overwritten classifications{note}: {stats['overwritten']}")
    lines.append(f"Skipped (same prompt_version): {stats['skipped']}")
    lines.append("")
    lines.append("Pass 1:")
    lines.append(f"  passed:  {stats['p1_passed']}")
    lines.append(f"  rejected: {stats['p1_rejected']}")
    lines.append(f"  errored: {stats['p1_errored']}")
    if stats["p1_reject_reasons"]:
        lines.append("  Top reasons:")
        for reason, count in stats["p1_reject_reasons"].most_common(10):
            lines.append(f"    {count:>4}  {reason}")
    lines.append("")
    lines.append("Pass 2 (only for Pass 1 passes):")
    lines.append(f"  extracted: {stats['p2_ok']}")
    lines.append(f"  errored:   {stats['p2_errored']}")
    if stats["p2_flags"]:
        lines.append("  Flag counts:")
        for flag, count in stats["p2_flags"].most_common(20):
            lines.append(f"    {count:>4}  {flag}")
    lines.append("")
    lines.append(f"Estimated cost: ${stats['cost']:.4f}")
    if stats["budget_exceeded"]:
        lines.append(
            f"STOPPED: cost cap reached. {remaining} candidates remain."
        )
    elif remaining:
        lines.append(f"Candidates remaining (stage='fetched'): {remaining}")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pass 1 and Pass 2 on fetched candidates."
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N candidates (positive integer).",
    )
    p.add_argument(
        "--candidate-id", type=int, default=None,
        help="Process only this candidate (any stage).",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Use mock provider; write nothing to real tables.",
    )
    p.add_argument(
        "--provider", default="mock", choices=["mock", "deepseek"],
        help="LLM provider (default: mock; mock requires --dry-run).",
    )
    return p.parse_args(argv)


def run(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.provider == "mock" and not args.dry_run:
        print(
            "ERROR: mock provider requires --dry-run "
            "(mock replies must not be written to the real table). "
            "Use --provider deepseek for real runs.",
            file=sys.stderr,
        )
        return 2

    try:
        settings = get_settings()
        schema = get_schema()
        rubrics = get_rubrics()
        validation = get_validation()
        prompt1 = get_prompts(PASS1_PROMPT)
        prompt2 = get_prompts(PASS2_PROMPT)
        llm_cfg = get_llm_config()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR loading config: {exc}", file=sys.stderr)
        return 2

    try:
        provider = get_provider(args.provider, settings=settings)
    except (LLMNotConfigured, LLMConfigError) as exc:
        print(f"ERROR creating provider: {exc}", file=sys.stderr)
        return 2

    prompt_version = _prompt_version_json()
    model = getattr(provider, "model", "unknown")

    stats: dict[str, Any] = {
        "processed": 0,
        "inserted": 0,
        "overwritten": 0,
        "skipped": 0,
        "p1_passed": 0,
        "p1_rejected": 0,
        "p1_errored": 0,
        "p1_reject_reasons": Counter(),
        "p2_ok": 0,
        "p2_errored": 0,
        "p2_flags": Counter(),
        "cost": 0.0,
        "budget_exceeded": False,
    }

    with Database() as db:
        candidates = _select_candidates(
            db, limit=args.limit, candidate_id=args.candidate_id
        )
        if not candidates:
            print("No candidates to process.")
            return 0

        for cand in candidates:
            cid = int(cand["candidate_id"])

            existing = _existing_classification(db, cid)
            if (
                existing is not None
                and (existing["prompt_version"] or "") == prompt_version
            ):
                stats["skipped"] += 1
                logger.info(
                    "Skipping candidate %s (already classified with %s)",
                    cid, prompt_version,
                )
                continue

            text = _load_text(cand["text_path"])
            if text is None:
                logger.warning(
                    "Skipping candidate %s: text file missing or unreadable",
                    cid,
                )
                stats["p1_errored"] += 1
                stats["p1_reject_reasons"]["text_missing"] += 1
                continue

            try:
                p1 = classify_candidate(
                    candidate_id=cid,
                    text=text,
                    source_country=cand["src_country"],
                    source_name=cand["source_id"],
                    provider=provider,
                    prompt_template=prompt1,
                    schema=schema,
                    rubrics=rubrics,
                    llm_cfg=llm_cfg,
                )
            except BudgetExceeded:
                stats["budget_exceeded"] = True
                logger.warning(
                    "Budget exceeded during Pass 1 at candidate %s; "
                    "stopping run.", cid,
                )
                break
            except LLMError as exc:
                logger.warning(
                    "Pass 1 LLM error for candidate %s: %s", cid, exc
                )
                stats["p1_errored"] += 1
                stats["p1_reject_reasons"][
                    f"llm_error:{type(exc).__name__}"
                ] += 1
                continue

            stats["cost"] += p1.cost_usd
            stats["processed"] += 1

            if p1.passed:
                stats["p1_passed"] += 1
            else:
                is_error = (
                    p1.reason == "llm_error"
                    or p1.reason == "malformed_json"
                    or p1.reason.startswith("malformed_json_")
                )
                if is_error:
                    stats["p1_errored"] += 1
                else:
                    stats["p1_rejected"] += 1
                stats["p1_reject_reasons"][p1.reason] += 1

            p2_result: Optional[ExtractResult] = None
            if p1.passed:
                try:
                    p2_result = extract_candidate(
                        candidate_id=cid,
                        text=text,
                        source_language=cand["src_language"],
                        source_state_controlled=cand[
                            "src_state_controlled"
                        ],
                        source_tier=cand["src_tier"],
                        provider=provider,
                        prompt_template=prompt2,
                        schema=schema,
                        rubrics=rubrics,
                        validation=validation,
                        llm_cfg=llm_cfg,
                    )
                except BudgetExceeded:
                    stats["budget_exceeded"] = True
                    logger.warning(
                        "Budget exceeded during Pass 2 for %s; stopping.",
                        cid,
                    )
                    if not args.dry_run:
                        status = _write_classification(
                            db,
                            candidate_id=cid,
                            pass1_dict=p1.to_dict(),
                            pass2_dict=None,
                            model=model,
                            prompt_version=prompt_version,
                        )
                        stats[status] += 1
                        _update_candidate_stage(db, cid)
                    break
                except LLMError as exc:
                    logger.warning(
                        "Pass 2 LLM error for %s: %s", cid, exc
                    )
                    stats["p2_errored"] += 1
                    p2_result = None
                else:
                    stats["cost"] += p2_result.cost_usd
                    if p2_result.ok:
                        stats["p2_ok"] += 1
                        for flag in p2_result.flags:
                            stats["p2_flags"][flag.code] += 1
                    else:
                        stats["p2_errored"] += 1

            if not args.dry_run:
                status = _write_classification(
                    db,
                    candidate_id=cid,
                    pass1_dict=p1.to_dict(),
                    pass2_dict=(
                        p2_result.to_dict()
                        if p2_result is not None
                        else None
                    ),
                    model=model,
                    prompt_version=prompt_version,
                )
                stats[status] += 1
                _update_candidate_stage(db, cid)

        remaining = 0
        if not stats["budget_exceeded"]:
            rows = db.query(
                "SELECT COUNT(*) AS n FROM candidates "
                "WHERE stage = 'fetched' AND text_path IS NOT NULL"
            )
            remaining = int(rows[0]["n"]) if rows else 0

    print(_format_report(stats, dry_run=args.dry_run, remaining=remaining))
    return 0 if not stats["budget_exceeded"] else 1


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()