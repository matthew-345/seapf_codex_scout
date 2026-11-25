#!/usr/bin/env python3
"""Read-only diagnostic for Pass 1 / Pass 2 recall in codex-scout.

Prints a plain-text report to stdout. Never writes to the database, never
calls the network, never touches config, prompts, or any existing file.

Usage:
    python tools/diagnose_pass1.py
    python tools/diagnose_pass1.py --db data/codex.db
    python tools/diagnose_pass1.py --seed 999
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scout.db import Database  # noqa: E402

SAMPLE_SEED = 12345
SAMPLE_REJECTIONS = 8
SAMPLE_NO_POLICY_WORDS = 20
VALIDATOR_IDS_TO_CHECK = (28862, 28885, 28907, 27057, 28863)
V2_LIKE = "%pass2_v2%"


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def _load_json(raw):
    """Parse a JSON text column to dict, or {} on anything unexpected."""
    if not raw:
        return {}
    try:
        v = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return v if isinstance(v, dict) else {}


def _raw(p1):
    r = (p1 or {}).get("raw_json")
    return r if isinstance(r, dict) else {}


def _pipeline_verdict(p1):
    v = _raw(p1).get("pipeline_verdict")
    return v if isinstance(v, dict) else {}


def _pass1_reason(p1):
    r = _pipeline_verdict(p1).get("reason")
    if isinstance(r, str) and r:
        return r
    if isinstance(r, list) and r:
        return "list:" + "|".join(str(x) for x in r)
    return "(no reason)"


def _evidence_adoption(p1):
    ec = _raw(p1).get("evidence_check")
    if not isinstance(ec, dict):
        return "(missing)"
    v = ec.get("adoption")
    return "(missing)" if v is None else str(v)


def _normalise_exclusion(raw_val):
    if raw_val is None:
        return "(none)"
    if isinstance(raw_val, bool):
        return "True" if raw_val else "False"
    if isinstance(raw_val, str):
        s = raw_val.strip()
        return s if s else "(empty string)"
    if isinstance(raw_val, list):
        return "(empty list)" if not raw_val else "list:" + "|".join(str(x) for x in raw_val)
    if isinstance(raw_val, dict):
        return "dict:" + "|".join(f"{k}={v}" for k, v in raw_val.items())
    return f"({type(raw_val).__name__})"


def _exclusion(p1):
    return _normalise_exclusion(_raw(p1).get("exclusion_triggered"))


def _pass2_status_from_raw(raw):
    """One of: missing, bad-json, ok, ok-but-empty, failed:<reason>."""
    if raw is None or raw == "null":
        return "missing"
    try:
        p2 = json.loads(raw)
    except (ValueError, TypeError):
        return "bad-json"
    if p2 is None:
        return "missing"
    if not isinstance(p2, dict):
        return "bad-json"
    if p2.get("ok") is True and p2.get("extracted"):
        return "ok"
    if p2.get("ok") is True:
        return "ok-but-empty"
    return f"failed:{p2.get('reason') or 'no reason'}"


def _pass2_ok(p2):
    if not isinstance(p2, dict):
        return False
    return p2.get("ok") is True and bool(p2.get("extracted"))


def _outcome(p1, p2):
    """One of: p1_rejected, p1_passed_p2_bad, usable."""
    if (p1 or {}).get("passed") is not True:
        return "p1_rejected"
    if not _pass2_ok(p2):
        return "p1_passed_p2_bad"
    return "usable"


def _reason_contains(p1, needle):
    r = _pipeline_verdict(p1).get("reason")
    if isinstance(r, str):
        return needle in r
    if isinstance(r, list):
        return any(needle in str(x) for x in r)
    return False


def _clip(s, n):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + "…"


def _pick_rejection_samples(rows, n=SAMPLE_REJECTIONS):
    """Round-robin across distinct rejection reasons; return (samples, reasons)."""
    by_reason = defaultdict(list)
    for row in rows:
        p1 = _load_json(row["pass1_json"])
        if p1.get("passed") is True:
            continue
        by_reason[_pass1_reason(p1)].append(row)
    reasons = sorted(by_reason)
    samples = []
    while len(samples) < n and any(by_reason[r] for r in reasons):
        for r in reasons:
            if by_reason[r] and len(samples) < n:
                samples.append((r, by_reason[r].pop(0)))
    return samples, reasons


def _find_fetched_stage_sites(root: Path):
    """Read-only scan: files/lines mentioning both 'fetched' and stage/UPDATE."""
    hits = []
    for sub in ("", "tools", "scout"):
        d = root / sub if sub else root
        if not d.is_dir():
            continue
        for py in sorted(d.glob("*.py")):
            try:
                lines = py.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:
                continue
            for i, ln in enumerate(lines, 1):
                if "fetched" in ln and ("stage" in ln or "UPDATE" in ln):
                    hits.append((str(py.relative_to(root)), i, ln.strip()[:140]))
    return hits


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def _section_stage_lane(db):
    print("=== 1. Candidates by stage and lane ===")
    rows = db.query(
        "SELECT stage, lane, COUNT(*) AS n FROM candidates "
        "GROUP BY stage, lane ORDER BY stage, lane"
    )
    if not rows:
        print("  (no candidates)")
        return
    for r in rows:
        print(f"  stage={r['stage']!r:<14} lane={r['lane']!r:<14} n={r['n']}")


def _fetch_v2_rows(db):
    return db.query(
        """
        SELECT cl.candidate_id, cl.pass1_json, cl.pass2_json, cl.prompt_version,
               c.title, c.url, c.canonical_url,
               s.name AS source_name, s.tier AS src_tier, s.country AS src_country
        FROM classifications cl
        JOIN candidates c ON c.candidate_id = cl.candidate_id
        LEFT JOIN sources s ON s.source_id = c.source_id
        WHERE cl.prompt_version LIKE ?
        ORDER BY cl.candidate_id
        """,
        [V2_LIKE],
    )


def _section_pass_outcomes(db, rows_329):
    print()
    print("=== 2. Pass 1 / Pass 2 outcomes (v2 classifications) ===")
    total = db.query("SELECT COUNT(*) AS c FROM classifications")[0]["c"]
    print(f"  Total classifications: {total}")
    print(f"  v2 classifications (prompt_version LIKE {V2_LIKE!r}): {len(rows_329)}")
    print(f"  other classifications: {total - len(rows_329)}")

    reason_counts = Counter()
    evidence_counts = Counter()
    exclusion_counts = Counter()
    p2_status_counts = Counter()

    for row in rows_329:
        p1 = _load_json(row["pass1_json"])
        p2_raw = row["pass2_json"]
        reason_counts[_pass1_reason(p1)] += 1
        evidence_counts[_evidence_adoption(p1)] += 1
        exclusion_counts[_exclusion(p1)] += 1
        if p1.get("passed") is True:
            p2_status_counts[_pass2_status_from_raw(p2_raw)] += 1

    print()
    print("  Pass 1 outcome by pipeline_verdict.reason:")
    for k, v in sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {k}: {v}")

    print()
    print("  Pass 1 evidence_check.adoption values:")
    for k, v in sorted(evidence_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {k}: {v}")
    n_evidence_failed = evidence_counts.get("failed", 0)
    print(f"  Adoption evidence NOT accepted (adoption != 'passed'): {n_evidence_failed}")
    print("    NOTE: evidence_check has no separate 'verbatim' flag; only "
          "adoption in {passed, failed}. See ASSUMPTIONS.")

    print()
    print("  Pass 1 exclusion_triggered values:")
    for k, v in sorted(exclusion_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {k}: {v}")

    print()
    print("  Pass 1 passed -> Pass 2 status breakdown:")
    for k, v in sorted(p2_status_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {k}: {v}")
    p1_passed_p2_bad = sum(v for k, v in p2_status_counts.items() if k != "ok")
    print(f"  Pass 1 passed but Pass 2 missing/failed/empty: {p1_passed_p2_bad}")

    usable = db.list_validation_rows()
    usable_ids = sorted(r["candidate"]["candidate_id"] for r in usable)
    print()
    print(f"  Usable validator rows (db.list_validation_rows): {len(usable)}")
    print(f"  usable ids: {usable_ids}")


def _section_breakdown(rows_329):
    print()
    print("=== 3. Breakdown by source tier and country ===")
    by_tier = defaultdict(Counter)
    by_country = defaultdict(Counter)
    for row in rows_329:
        p1 = _load_json(row["pass1_json"])
        p2 = _load_json(row["pass2_json"]) if row["pass2_json"] else {}
        outcome = _outcome(p1, p2)
        tier = str(row["src_tier"]) if row["src_tier"] not in (None, "") else "(no tier)"
        country = str(row["src_country"]) if row["src_country"] not in (None, "") else "(unknown)"
        by_tier[tier][outcome] += 1
        by_tier[tier]["total"] += 1
        by_country[country][outcome] += 1
        by_country[country]["total"] += 1

    print("  By source tier:")
    for tier, cnt in sorted(by_tier.items()):
        print(f"    tier={tier:<10} total={cnt['total']:<5} "
              f"usable={cnt['usable']:<4} "
              f"p1_rejected={cnt['p1_rejected']:<5} "
              f"p1_passed_p2_bad={cnt['p1_passed_p2_bad']}")

    print("  By source country (top 20 by total):")
    ordered = sorted(by_country.items(), key=lambda kv: (-kv[1]["total"], kv[0]))[:20]
    for country, cnt in ordered:
        print(f"    country={country:<10} total={cnt['total']:<5} "
              f"usable={cnt['usable']:<4} "
              f"p1_rejected={cnt['p1_rejected']:<5} "
              f"p1_passed_p2_bad={cnt['p1_passed_p2_bad']}")
    if len(by_country) > 20:
        print(f"  ({len(by_country) - 20} more countries not shown)")


def _section_samples(rows_329):
    print()
    print("=== 4. Sample rejected rows (across distinct reasons) ===")
    samples, reasons = _pick_rejection_samples(rows_329)
    if not samples:
        print("  (no rejected v2 rows)")
    else:
        if len(reasons) < SAMPLE_REJECTIONS:
            print(f"  NOTE: only {len(reasons)} distinct rejection reason(s); "
                  f"filled {len(samples)} sample(s).")
        for reason, row in samples:
            p1 = _load_json(row["pass1_json"])
            raw = _raw(p1)
            title = _clip(row["title"], 90)
            source = row["source_name"] or "(no source)"
            country = row["src_country"] or "(unknown)"
            print(f"  #{row['candidate_id']}  reason={reason}  "
                  f"exclusion={_exclusion(p1)}  "
                  f"tier={row['src_tier'] or '(no tier)'}  country={country}")
            print(f"        source: {source}")
            print(f"        title: {title}")
            print(f"        rationale: {_clip(raw.get('rationale'), 200) or '(missing)'}")
            print(f"        evidence: {_clip(raw.get('adoption_evidence'), 200) or '(empty)'}")

    print()
    print("  Validator id presence check:")
    usable = db.list_validation_rows() if False else None  # see caller
    # We compute presence from db outside; this function only prints the header
    # so callers can append results. (Kept here for output ordering.)


def _print_validator_id_presence(usable_ids):
    for cid in VALIDATOR_IDS_TO_CHECK:
        present = "present" if cid in set(usable_ids) else "MISSING"
        print(f"    #{cid}: {present}")


def _section_no_policy_words(rows_329, seed):
    print()
    print(f"=== 5. Random sample: reason == 'no_policy_words' (seed={seed}) ===")
    hits = [r for r in rows_329
            if _reason_contains(_load_json(r["pass1_json"]), "no_policy_words")]
    print(f"  matching rows: {len(hits)}")
    if not hits:
        print("  (none)")
        return
    rng = random.Random(seed)
    picked = rng.sample(hits, min(SAMPLE_NO_POLICY_WORDS, len(hits)))
    for row in picked:
        print(f"  #{row['candidate_id']}  tier={row['src_tier'] or '(no tier)'}  "
              f"title: {_clip(row['title'], 90)}")


def _section_cost(db):
    print()
    print("=== 6. Cost per provider and lane ===")
    rows = db.query(
        """
        SELECT provider, lane, COUNT(*) AS entries,
               SUM(amount_usd) AS total_usd, SUM(units) AS total_units
        FROM cost_ledger
        GROUP BY provider, lane
        ORDER BY provider, lane
        """
    )
    if not rows:
        print("  (no cost_ledger entries)")
        return
    grand = 0.0
    for r in rows:
        usd = float(r["total_usd"] or 0.0)
        grand += usd
        print(f"  provider={r['provider']:<10} lane={r['lane']:<10} "
              f"entries={r['entries']:<6} units={r['total_units'] or 0:<8} "
              f"total_usd=${usd:.4f}")
    print(f"  grand total: ${grand:.4f}")


def _section_fetch_step(root: Path):
    print()
    print("=== 7. What moves new -> fetched ===")
    hits = _find_fetched_stage_sites(root)
    writes, reads = [], []
    for path, lineno, text in hits:
        if path == "tools/diagnose_pass1.py":
            continue  # ignore our own scanner output lines
        looks_like_write = (
            ("UPDATE candidates" in text and "fetched" in text)
            or ('{"stage":' in text and "fetched" in text)
            or ("'stage':" in text and "fetched" in text)
            or ("stage=" in text and "fetched" in text and "WHERE" not in text)
        )
        (writes if looks_like_write else reads).append((path, lineno, text))

    if writes:
        print("  WRITE candidates (these set stage='fetched'):")
        for p, n, t in writes:
            print(f"    {p}:{n}: {t}")
    else:
        print("  No WRITE of stage='fetched' found by the single-quote scan.")
        print("  Everything found is a READ or a print:")
        for p, n, t in reads:
            print(f"    {p}:{n}: {t}")
        print()
        print("  The real fetch step likely uses double quotes or a helper.")
        print("  To locate it, run and paste:")
        print("    grep -rn '\"fetched\"' tools/ scout/ --include='*.py'")
        print("    grep -rn 'set_stage\\|mark_fetched\\|update_candidate_stage' tools/ scout/ --include='*.py'")
        print("    grep -rln 'prefilter\\|fetch_candidate\\|def fetch' tools/ scout/ --include='*.py'")
        print("  A cap/limit/filter in that step is the most likely reason 485")
        print("  candidates stay at 'new'.")

    # Direct evidence from the repo we already saw
    print()
    print("  Known from pasted files:")
    print("    tools/run_classify.py  only moves stage='classified' "
          "(_update_candidate_stage).")
    print("    tools/run_scout.py     prints fetch counts (lines 62, 72) but "
          "does not itself write stage='fetched'.")

# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=None,
                    help="Path to codex.db (default: data/codex.db)")
    ap.add_argument("--limit-free", action="store_true",
                    help="No artificial limit (this is the default; kept for symmetry).")
    ap.add_argument("--seed", type=int, default=SAMPLE_SEED,
                    help=f"Fixed random seed for the no_policy_words sample (default {SAMPLE_SEED}).")
    args = ap.parse_args(argv)

    db_kwargs = {"db_path": args.db} if args.db else {}
    with Database(**db_kwargs) as db:
        _section_stage_lane(db)
        rows_329 = _fetch_v2_rows(db)
        _section_pass_outcomes(db, rows_329)
        _section_breakdown(rows_329)
        _section_samples(rows_329)
        usable_ids = [r["candidate"]["candidate_id"] for r in db.list_validation_rows()]
        _print_validator_id_presence(usable_ids)
        _section_no_policy_words(rows_329, args.seed)
        _section_cost(db)
        _section_fetch_step(ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())