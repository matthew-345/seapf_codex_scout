"""Sitemap discovery adapter.

Fetches a source's sitemap_url (via scout.fetch.fetch so robots, rate
limiting, retries and the time cap all apply), parses it with the standard
library XML parser, and returns one Candidate per <loc> entry.

Both sitemap shapes are supported:
- <urlset>  — a flat list of <url><loc>...</loc></url> entries.
- <sitemapindex> — a list of <sitemap><loc>child.xml</loc></sitemap>
  references; the adapter fetches up to MAX_CHILD_SITEMAPS of those and
  aggregates their <url> entries. Failed children are skipped, not fatal.

Gzipped sitemaps served as .xml.gz are transparently decompressed (gzip
magic bytes are detected on the raw bytes; requests handles
Content-Encoding: gzip on its own).

Sitemaps do not carry titles. Candidates from this adapter therefore have
an empty title. The prefilter's Tier 1 exemption is what lets those
candidates survive; Tier 3 sources with sitemap-only discovery will
currently be dropped by the headline filter. That is intentional and can be
reconsidered separately.

<lastmod> is used as published_at when present, because it is the only
per-URL date signal a sitemap carries. A URL with no <lastmod> gets
published_at=None; the prefilter decides what to do with undated
candidates.

Health values emitted by this adapter:

- ok              — sitemap parsed with at least one URL entry
- redirected      — sitemap fetched and parsed, and the final URL differs
                    from the configured sitemap_url
- empty           — sitemap parsed but had no usable URL entries
- not_configured  — no sitemap_url configured, or the source is ineligible
                    (out_of_scope, duplicate, Australia / New Zealand)
- unreachable     — the parent sitemap fetch failed (see .reason)
- error           — XML parse error on the parent, unexpected root element,
                    or an unexpected exception (defensive)
"""
from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from typing import Any, Mapping

from scout.discovery.base import (
    HEALTH_EMPTY,
    HEALTH_ERROR,
    HEALTH_NOT_CONFIGURED,
    HEALTH_OK,
    HEALTH_REDIRECTED,
    HEALTH_UNREACHABLE,
    Candidate,
    DiscoveryResult,
    is_eligible,
    make_candidate,
    parse_published_date,
    read_field,
    source_country,
)
from scout.fetch import FetchConfig, fetch


ADAPTER_NAME = "sitemap"

# How many child sitemaps to follow when the root is a <sitemapindex>. A well
# designed index typically has 1 to 50 children; fetching all of them would
# cost one rate-limited request per child per source. 10 is a conservative
# default and can be raised later if the pipeline budget allows.
MAX_CHILD_SITEMAPS = 10

# Countries outside Codex Scout scope. No candidate may ever be created for
# them, even if a misconfigured source slips through the registry.
_EXCLUDED_COUNTRIES = frozenset({"australia", "new zealand"})

# gzip magic bytes; .xml.gz files often arrive with no Content-Encoding
# header, so the bytes themselves are the only reliable signal.
_GZIP_MAGIC = b"\x1f\x8b"


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------

def _strip_ns(tag: str) -> str:
    """Return 'loc' from '{http://www.sitemaps.org/schemas/sitemap/0.9}loc'."""
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _maybe_decompress(content: bytes) -> bytes:
    """Decompress a gzipped sitemap, else return the bytes unchanged."""
    if len(content) >= 2 and content[:2] == _GZIP_MAGIC:
        try:
            return gzip.decompress(content)
        except Exception:
            return content
    return content


def _parse_urls_from_urlset(root: ET.Element) -> list[dict[str, str | None]]:
    """Return [{'loc': ..., 'lastmod': ...}] from a <urlset> root."""
    entries: list[dict[str, str | None]] = []
    for child in root:
        if _strip_ns(child.tag) != "url":
            continue
        loc: str | None = None
        lastmod: str | None = None
        for sub in child:
            name = _strip_ns(sub.tag)
            if name == "loc" and sub.text:
                loc = sub.text.strip()
            elif name == "lastmod" and sub.text:
                lastmod = sub.text.strip()
        if loc:
            entries.append({"loc": loc, "lastmod": lastmod})
    return entries


def _parse_sitemap_refs(root: ET.Element) -> list[str]:
    """Return child sitemap URLs from a <sitemapindex> root."""
    refs: list[str] = []
    for child in root:
        if _strip_ns(child.tag) != "sitemap":
            continue
        for sub in child:
            if _strip_ns(sub.tag) == "loc" and sub.text:
                refs.append(sub.text.strip())
    return refs


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class SitemapAdapter:
    """Discover new candidates from a source's sitemap."""

    name = ADAPTER_NAME

    def discover(
        self,
        source: Mapping[str, Any],
        *,
        rate_limiter: Any,
        session: Any = None,
    ) -> DiscoveryResult:
        source_id = read_field(source, "source_id")
        try:
            return self._discover(source_id, source, rate_limiter, session)
        except Exception as exc:  # defensive; should not happen for well-behaved input
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_ERROR,
                reason=f"unexpected error: {exc!r}",
            )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _discover(
        self,
        source_id: int | None,
        source: Mapping[str, Any],
        rate_limiter: Any,
        session: Any,
    ) -> DiscoveryResult:
        if not is_eligible(source):
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_NOT_CONFIGURED,
                reason="source is out_of_scope or a duplicate",
            )

        country = (source_country(source) or "").lower()
        if country in _EXCLUDED_COUNTRIES:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_NOT_CONFIGURED,
                reason=f"country in scope exclusion list: {country}",
            )

        sitemap_url = read_field(source, "sitemap_url")
        if not sitemap_url:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_NOT_CONFIGURED,
                reason="no sitemap_url configured for this source",
            )

        config = FetchConfig.from_settings()

        # 1) Fetch the root sitemap.
        parent_doc = fetch(
            sitemap_url,
            rate_limiter,
            session=session,
            config=config,
            extract_text=False,
        )
        if parent_doc.status != "fetched":
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_UNREACHABLE,
                reason=parent_doc.failure_reason or parent_doc.error_class,
                http_status=parent_doc.http_status,
                final_url=parent_doc.final_url,
            )

        raw = _maybe_decompress(parent_doc.raw_content or b"")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_ERROR,
                reason=f"XML parse error: {exc}",
                http_status=parent_doc.http_status,
                final_url=parent_doc.final_url,
            )

        root_name = _strip_ns(root.tag)

        # 2) Aggregate URL entries, following a sitemap index if needed.
        url_entries: list[dict[str, str | None]] = []
        if root_name == "urlset":
            url_entries = _parse_urls_from_urlset(root)
        elif root_name == "sitemapindex":
            child_refs = _parse_sitemap_refs(root)[:MAX_CHILD_SITEMAPS]
            for child_url in child_refs:
                child_doc = fetch(
                    child_url,
                    rate_limiter,
                    session=session,
                    config=config,
                    extract_text=False,
                )
                if child_doc.status != "fetched":
                    continue  # skip failed children; keep what we have
                child_raw = _maybe_decompress(child_doc.raw_content or b"")
                try:
                    child_root = ET.fromstring(child_raw)
                except ET.ParseError:
                    continue
                if _strip_ns(child_root.tag) == "urlset":
                    url_entries.extend(_parse_urls_from_urlset(child_root))
        else:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_ERROR,
                reason=f"unexpected root element: {root_name!r}",
                http_status=parent_doc.http_status,
                final_url=parent_doc.final_url,
            )

        # 3) Build candidates.
        candidates: list[Candidate] = []
        for entry in url_entries:
            loc = entry.get("loc") or ""
            lastmod = entry.get("lastmod")
            published = parse_published_date(lastmod) if lastmod else None
            cand = make_candidate(
                source_id=source_id,
                url=loc,
                title="",  # sitemaps do not carry titles
                published_at=published,
                discovered_via=ADAPTER_NAME,
            )
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_EMPTY,
                reason="sitemap parsed but had no usable URLs",
                http_status=parent_doc.http_status,
                final_url=parent_doc.final_url,
            )

        health = HEALTH_OK
        if parent_doc.final_url and parent_doc.final_url != sitemap_url:
            health = HEALTH_REDIRECTED

        return DiscoveryResult(
            source_id=source_id,
            health=health,
            candidates=candidates,
            http_status=parent_doc.http_status,
            final_url=parent_doc.final_url,
        )