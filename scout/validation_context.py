"""Shared validator-context builders.

Moved verbatim from tools/validate_report.py so other tools
(e.g. scout/events.py) can build the validator context from the live
sources table.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import yaml

from scout.validate import build_context

ROOT = Path(__file__).resolve().parent.parent


def _load_yaml(p):
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _bare_host_from_url(url):
    try:
        p = urlparse(str(url or "").strip())
    except Exception:
        return ""
    if p.scheme not in ("http", "https"):
        return ""
    h = (p.hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def _clean_domain(d):
    if not isinstance(d, str):
        return ""
    s = d.strip().lower()
    if "://" in s:
        s = _bare_host_from_url(s) or ""
    if s.startswith("www."):
        s = s[4:]
    return s.rstrip("/")


def build_context_from_sources(sources):
    schema = _load_yaml(ROOT / "config" / "schema.yaml")
    vocab = schema.get("vocabularies") or {}

    official = set()
    news = set()
    fallback_count = 0
    tier_null_count = 0

    for src in sources:
        od = _clean_domain(src.get("official_domain") or "")
        tier = str(src.get("tier") or "")
        if tier == "":
            tier_null_count += 1
        if od:
            if tier == "3":
                news.add(od)
            else:
                official.add(od)
            continue
        if tier in ("1", "2"):
            h = _bare_host_from_url(src.get("url"))
            if h:
                official.add(h)
                fallback_count += 1
        elif tier == "3":
            h = _bare_host_from_url(src.get("url"))
            if h:
                news.add(h)

    ctx = build_context(
        vocab=vocab,
        official_domains=official,
        news_domains=news,
        approved_pairs=set(),
        approved_count=0,
    )
    return ctx, {
        "official_count": len(official),
        "news_count": len(news),
        "fallback_count": fallback_count,
        "tier_null_count": tier_null_count,
        "source_count": len(sources),
    }