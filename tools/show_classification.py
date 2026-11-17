"""tools/show_classification.py

Print the text excerpt, Pass 1 and Pass 2 JSON for one candidate.
Read-only. Does not call any LLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scout.db import Database  # noqa: E402


def _load_text_excerpt(text_path: Optional[str], max_chars: int = 500) -> str:
    if not text_path:
        return "(no text_path)"
    p = Path(text_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.exists():
        return f"(text file missing: {p})"
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"(cannot read: {exc})"
    suffix = "..." if len(text) > max_chars else ""
    return text[:max_chars] + suffix


def _pretty(json_str: Optional[str]) -> str:
    if not json_str:
        return "(none)"
    try:
        return json.dumps(
            json.loads(json_str), indent=2, ensure_ascii=False
        )
    except json.JSONDecodeError:
        return f"(invalid JSON)\n{json_str}"


def show(candidate_id: int) -> int:
    with Database() as db:
        cand = db.get("candidates", {"candidate_id": candidate_id})
        if cand is None:
            print(
                f"No candidate with id {candidate_id}.", file=sys.stderr
            )
            return 1

        print("=" * 70)
        print(f"Candidate {candidate_id}")
        print("=" * 70)
        print(f"url:            {cand['url']}")
        print(f"title:          {cand['title']}")
        print(f"source_id:      {cand['source_id']}")
        print(f"stage:          {cand['stage']}")
        print(f"language:       {cand['language']}")
        print(f"text_path:      {cand['text_path']}")
        print()
        print("--- TEXT EXCERPT ---")
        print(_load_text_excerpt(cand["text_path"]))
        print()

        cls = db.get(
            "classifications", {"candidate_id": candidate_id}
        )
        if cls is None:
            print("(no classification row for this candidate)")
            return 0

        print("--- CLASSIFICATION META ---")
        print(f"model:          {cls['model']}")
        print(f"prompt_version: {cls['prompt_version']}")
        print(f"created_at:     {cls['created_at']}")
        print()
        print("--- PASS 1 ---")
        print(_pretty(cls["pass1_json"]))
        print()
        print("--- PASS 2 ---")
        print(_pretty(cls["pass2_json"]))
    return 0


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="Show one candidate's text excerpt and classification."
    )
    p.add_argument("--candidate-id", type=int, required=True)
    args = p.parse_args(argv)
    sys.exit(show(args.candidate_id))


if __name__ == "__main__":
    main()