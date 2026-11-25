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

PASS1_PROMPT = "pass1_v3"
PASS2_PROMPT = "pass2_v2"

# Safety net: refuse a --reclassify run that would replace more than this.
# config/llm.yaml was inspected and has no max_reclassify_per_run key, and
# Hard Rule 1 forbids editing it without permission, so this is a module
# constant for now.
MAX_RECLASSIFY_PER_RUN = 400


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


def _stored_text_exists(cand) -> bool:
    """True if the candidate's text_path points at a file that exists.

    Mirrors the path resolution used by _load_text, but does not read it.
    """
    text_path = cand["text_path"]
    if not text_path:
        return False
    p = Path(text_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p.exists()


def _select_candidates_for_run(
    db: Database,
    *,
    limit: Optional[int],
    candidate_id: Optional[int],
    reclassify: bool,
) -> list:
    """Selection used by run().

    Default behaviour is unchanged (delegates to _select_candidates).
    With reclassify=True, also include stage 'classified' rows; the
    prompt_version comparison still happens later in _classify_targets.
    """
    if not reclassify:
        return _select_candidates(
            db, limit=limit, candidate_id=candidate_id
        )
    if candidate_id is not None:
        return _select_candidates(
            db, limit=limit, candidate_id=candidate_id
        )
    base_sql = """
        SELECT c.*,
               s.country AS src_country,
               s.tier AS src_tier,
               s.state_controlled AS src_state_controlled,
               s.language AS src_language
        FROM candidates c
        LEFT JOIN sources s ON c.source_id = s.source_id
    """
    rows = db.query(
        base_sql
        + " WHERE c.stage IN ('fetched', 'classified')"
        + " AND c.text_path IS NOT NULL"
        + " ORDER BY c.candidate_id"
    )
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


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


def _cost_cap_from_config(llm_cfg: dict) -> float:
    value = llm_cfg.get("cost_cap_usd")
    return float(value) if value is not None else 0.60


def _pricing_block(llm_cfg: dict) -> dict:
    return llm_cfg.get("pricing") or {}


def _estimate_cost_from_chars(
    *, total_chars: int, pricing: dict
) -> Optional[float]:
    """Rough 2-pass estimate. chars/4 tokens in, half that out, x2 passes."""
    if not pricing or not pricing.get("verified"):
        return None
    input_price = pricing.get("input_per_million_usd")
    output_price = pricing.get("output_per_million_usd")
    if input_price is None or output_price is None:
        return None
    tokens_in = total_chars / 4.0
    tokens_out = tokens_in / 2.0
    cost_per_pass = (
        tokens_in * float(input_price) + tokens_out * float(output_price)
    ) / 1_000_000.0
    return cost_per_pass * 2.0


# ---------------------------------------------------------------------------
# Cost ledger write (FIX B)
# ---------------------------------------------------------------------------
# cost_ledger.lane CHECK allows ('registry','inbox','search'); candidates.lane
# additionally allows 'web_search'. Map the one extra value; pass others.
_LEDGER_LANE_MAP = {
    "registry": "registry",
    "inbox": "inbox",
    "search": "search",
    "web_search": "search",
}


def _ledger_lane(candidate_lane: Optional[str]) -> str:
    lane = (candidate_lane or "").strip()
    return _LEDGER_LANE_MAP.get(lane, "registry")


def _record_llm_cost(
    db: Database,
    *,
    provider_name: str,
    candidate,
    result,
) -> None:
    """Write one real LLM call to cost_ledger.

    No-op for non-real providers (mock) and for zero-token/zero-cost results
    (e.g., skip results or failed calls). Both rules also keep us inside the
    cost_ledger CHECK constraints (provider IN ('deepseek','perplexity')).
    """
    if provider_name not in ("deepseek", "perplexity"):
        return
    cost = float(getattr(result, "cost_usd", 0.0) or 0.0)
    units = int(getattr(result, "input_tokens", 0) or 0) + int(
        getattr(result, "output_tokens", 0) or 0
    )
    if units == 0 and cost == 0.0:
        return
    db.record_cost(
        provider=provider_name,
        lane=_ledger_lane(candidate["lane"]),
        run_id=None,
        candidate_id=int(candidate["candidate_id"]),
        units=units,
        amount_usd=cost,
    )


def _classify_targets(
    candidates,
    db: "Database",
    current_prompt_version: str,
    reclassify: bool,
):
    """Return (targets, skipped, to_replace).

    targets: list of (candidate_row, existing_classification_or_None)
    skipped: count of candidates that would not be touched
    to_replace: list of candidate_rows whose existing classification is
                older than current and would be archived+overwritten
    """
    targets: list = []
    skipped = 0
    to_replace: list = []
    for cand in candidates:
        cid = int(cand["candidate_id"])
        existing = _existing_classification(db, cid)
        if existing is None:
            targets.append((cand, None))
        elif reclassify and existing["prompt_version"] != current_prompt_version:
            targets.append((cand, existing))
            to_replace.append(cand)
        else:
            skipped += 1
    return targets, skipped, to_replace


def _format_dry_run(
    *,
    would_classify: int,
    would_replace: int,
    skipped: int,
    estimated_cost: Optional[float],
    cap: float,
    skipped_no_text: int = 0,
    no_text_ids: Optional[list] = None,
    considered: Optional[int] = None,
) -> str:
    lines = ["=== DRY RUN (no network, no data written) ==="]
    lines.append(f"Would classify (new candidates): {would_classify}")
    lines.append(f"Would replace (older prompt_version): {would_replace}")
    lines.append(f"Skipped (already classified): {skipped}")
    lines.append(f"Skipped (no stored text): {skipped_no_text}")
    if no_text_ids:
        shown = ", ".join(str(i) for i in no_text_ids[:5])
        lines.append(f"  candidate ids: {shown}")
    if estimated_cost is None:
        lines.append("Estimated cost: price unknown")
    else:
        lines.append(
            f"Estimated cost: ${estimated_cost:.4f} "
            "(estimate only; chars/4 tokens, 2 passes)"
        )
    lines.append(f"Cost cap: ${cap:.2f}")
    if considered is not None:
        lines.append(f"Considered: {considered}")
    return "\n".join(lines)


def _format_report(stats: dict, *, dry_run: bool, remaining: int) -> str:
    lines: list[str] = []
    head = "DRY RUN (mock provider, no data written)" if dry_run else "RUN"
    lines.append(f"=== {head} ===")
    lines.append(f"Processed: {stats['processed']}")
    note = " (dry-run, not written)" if dry_run else ""
    lines.append(f"Inserted classifications{note}: {stats['inserted']}")
    lines.append(f"Overwritten classifications{note}: {stats['overwritten']}")
    lines.append(f"Reclassified (archived): {stats.get('reclassified', 0)}")
    lines.append(f"Skipped (same prompt_version): {stats['skipped']}")
    lines.append(f"Skipped (no stored text): {stats.get('skipped_no_text', 0)}")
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
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--candidate-id", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="Estimate only; no writes, no network.")
    p.add_argument("--provider", default="mock",
                   choices=["mock", "deepseek"])
    p.add_argument("--reclassify", action="store_true",
                   help="Re-run candidates classified under an older "
                        "prompt_version (archives old row first).")
    p.add_argument("--yes", action="store_true",
                   help="Skip the --reclassify confirmation prompt.")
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
    except Exception as exc:
        print(f"ERROR loading config: {exc}", file=sys.stderr)
        return 2

    # N2-D: cost cap from config replaces env-based default.
    cost_cap = _cost_cap_from_config(llm_cfg)
    settings["max_cost_usd_per_run"] = cost_cap

    prompt_version = _prompt_version_json()
    default_model = llm_cfg.get("default_model", "unknown")

    print(f"Model: {default_model}")
    print(f"Prompt versions: {prompt_version}")

    # Provider creation: SKIP for dry-run (no key, no network).
    provider = None
    if not args.dry_run:
        try:
            provider = get_provider(args.provider, settings=settings)
        except (LLMNotConfigured, LLMConfigError) as exc:
            print(f"ERROR creating provider: {exc}", file=sys.stderr)
            return 2

    stats: dict[str, Any] = {
        "processed": 0,
        "inserted": 0,
        "overwritten": 0,
        "reclassified": 0,
        "skipped": 0,
        "skipped_no_text": 0,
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
        candidates = _select_candidates_for_run(
            db,
            limit=args.limit,
            candidate_id=args.candidate_id,
            reclassify=args.reclassify,
        )
        if not candidates:
            print("No candidates to process.")
            return 0

        targets, skipped, _to_replace_unused = _classify_targets(
            candidates, db, prompt_version, args.reclassify
        )

        # Split targets by whether the stored text file actually exists.
        targets_with_text: list = []
        no_text_ids: list[int] = []
        for cand, existing in targets:
            if _stored_text_exists(cand):
                targets_with_text.append((cand, existing))
            else:
                no_text_ids.append(int(cand["candidate_id"]))
        targets = targets_with_text
        to_replace = [cand for cand, existing in targets if existing is not None]
        skipped_no_text = len(no_text_ids)

        stats["skipped"] = skipped
        stats["skipped_no_text"] = skipped_no_text

        # Safety net: refuse an implausibly large reclassify run.
        if args.reclassify and len(to_replace) > MAX_RECLASSIFY_PER_RUN:
            print(
                f"REFUSING to reclassify {len(to_replace)} candidates: "
                f"this is above the safety limit of "
                f"{MAX_RECLASSIFY_PER_RUN}. Nothing was changed. "
                "This usually means a selection bug."
            )
            return 2

        # Dry-run path ---------------------------------------------------
        if args.dry_run:
            total_chars = 0
            for cand, _ in targets:
                t = _load_text(cand["text_path"])
                if t:
                    total_chars += len(t)
            estimate = _estimate_cost_from_chars(
                total_chars=total_chars,
                pricing=_pricing_block(llm_cfg),
            )
            print(_format_dry_run(
                would_classify=sum(1 for _, e in targets if e is None),
                would_replace=len(to_replace),
                skipped=skipped,
                estimated_cost=estimate,
                cap=cost_cap,
                skipped_no_text=skipped_no_text,
                no_text_ids=no_text_ids,
                considered=len(candidates),
            ))
            return 0

        # --reclassify confirmation (unless --yes) -----------------------
        if args.reclassify and to_replace and not args.yes:
            total_chars = 0
            for cand, _ in targets:
                t = _load_text(cand["text_path"])
                if t:
                    total_chars += len(t)
            estimate = _estimate_cost_from_chars(
                total_chars=total_chars,
                pricing=_pricing_block(llm_cfg),
            )
            print(
                f"About to reclassify {len(to_replace)} candidate(s) "
                f"under prompt_version {prompt_version}."
            )
            if estimate is None:
                print("Estimated cost: price unknown")
            else:
                print(f"Estimated cost: ${estimate:.4f} (estimate only)")
            print(f"Cost cap: ${cost_cap:.2f}")
            try:
                answer = input("Type YES to continue: ").strip()
            except EOFError:
                answer = ""
            if answer != "YES":
                print("Aborted.")
                return 0

        # Main loop ------------------------------------------------------
        for cand, existing in targets:
            cid = int(cand["candidate_id"])
            text = _load_text(cand["text_path"])
            if text is None:
                logger.warning(
                    "Skipping candidate %s: text file missing or unreadable",
                    cid,
                )
                stats["skipped_no_text"] += 1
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
                    "Budget exceeded during Pass 1 at candidate %s; stopping.",
                    cid,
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
            _record_llm_cost(
                db,
                provider_name=getattr(provider, "name", ""),
                candidate=cand,
                result=p1,
            )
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
                        source_state_controlled=cand["src_state_controlled"],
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
                        "Budget exceeded during Pass 2 for %s; stopping.", cid
                    )
                    if existing is not None:
                        db.archive_classification(cid)
                        stats["reclassified"] += 1
                    status = _write_classification(
                        db,
                        candidate_id=cid,
                        pass1_dict=p1.to_dict(),
                        pass2_dict=None,
                        model=default_model,
                        prompt_version=prompt_version,
                    )
                    stats[status] += 1
                    _update_candidate_stage(db, cid)
                    break
                except LLMError as exc:
                    logger.warning("Pass 2 LLM error for %s: %s", cid, exc)
                    stats["p2_errored"] += 1
                    p2_result = None
                else:
                    stats["cost"] += p2_result.cost_usd
                    _record_llm_cost(
                        db,
                        provider_name=getattr(provider, "name", ""),
                        candidate=cand,
                        result=p2_result,
                    )
                    if p2_result.ok:
                        stats["p2_ok"] += 1
                        for flag in p2_result.flags:
                            stats["p2_flags"][flag.code] += 1
                    else:
                        stats["p2_errored"] += 1

            # N2-F: archive old classification before overwrite.
            if existing is not None:
                db.archive_classification(cid)
                stats["reclassified"] += 1

            status = _write_classification(
                db,
                candidate_id=cid,
                pass1_dict=p1.to_dict(),
                pass2_dict=(
                    p2_result.to_dict() if p2_result is not None else None
                ),
                model=default_model,
                prompt_version=prompt_version,
            )
            stats[status] += 1
            _update_candidate_stage(db, cid)

        # Remaining count: always computed, even when budget exceeded.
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
