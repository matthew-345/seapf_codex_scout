"""Map real stored classification JSON onto the validator row shape.

Real payload shapes (verified against tools/run_classify.py and one live row):

    pass2_json = {
        "candidate_id", "ok", "reason",
        "extracted": {validated fields ...},   <- normalised by extract.py
        "raw_json":  {raw LLM output ...},     <- includes implementation_basis
        "flags", "confidence", "model", ...
    }

    pass1_json = {
        "candidate_id", "passed", "reason",
        "raw_json": {
            "adoption_evidence", "evidence_check", "pipeline_verdict", ...
        },
        "evidence_verified", "confidence", ...
    }

field_map in config/validation.yaml uses dotted paths prefixed with
"pass1." or "pass2.". Anything prefixed with "<" is a computed field that
the adapter fills directly and is skipped by the loop.

No network, no database, no exceptions on missing keys.
"""
from __future__ import annotations


_COMPUTED_FIELDS_MARKER = "<"


def _get_path(root, dotted):
    """Dotted lookup that returns None on any missing/None hop."""
    if not isinstance(root, dict) or not dotted:
        return None
    cur = root
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
        if cur is None:
            return None
    return cur


def row_from_classification(candidate, pass1, pass2, source, field_map):
    """Build a validator row from real DB records. Never raises."""
    candidate = candidate or {}
    pass1 = pass1 if isinstance(pass1, dict) else {}
    pass2 = pass2 if isinstance(pass2, dict) else {}
    source = source if isinstance(source, dict) else {}
    field_map = field_map if isinstance(field_map, dict) else {}

    row = {}
    for row_field, spec in field_map.items():
        if not isinstance(spec, str):
            continue
        if spec.startswith(_COMPUTED_FIELDS_MARKER):
            continue
        if spec.startswith("pass1."):
            row[row_field] = _get_path(pass1, spec[len("pass1."):])
        elif spec.startswith("pass2."):
            row[row_field] = _get_path(pass2, spec[len("pass2."):])
        else:
            # Defensive fallback for a bare key: try pass2.extracted first,
            # then pass2.raw_json, then pass1.raw_json.
            v = _get_path(pass2, "extracted." + spec)
            if v is None:
                v = _get_path(pass2, "raw_json." + spec)
            if v is None:
                v = _get_path(pass1, "raw_json." + spec)
            row[row_field] = v

    # H3: verified only when the mechanical check explicitly passed.
    verdict = _get_path(pass1, "raw_json.evidence_check.adoption")
    row["adoption_evidence_verified"] = (verdict == "passed")

    # Official Source URL rule (spec D1): tier 1/2 -> candidate URL.
    # Real DB: sources.tier is NULL for every source. Treat NULL as
    # "unknown tier" and use the candidate URL so H2 has something to
    # check (news sites will still fail via news_domains/unofficial list,
    # unknown hosts produce S7 in learning mode). Flag this in the summary.
    tier = source.get("tier")
    tier_s = str(tier) if tier is not None else ""
    if tier_s == "3":
        row["official_source_url"] = ""
    else:
        row["official_source_url"] = (
            candidate.get("canonical_url")
            or candidate.get("url")
            or ""
        )

    row["override_reason"] = ""
    row["source_language"] = (
        candidate.get("language")
        or source.get("language")
        or source.get("source_language")
        or ""
    )
    row["source_tier"] = tier_s or None
    row["state_controlled"] = bool(source.get("state_controlled"))
    row["corroborated"] = False
    return row