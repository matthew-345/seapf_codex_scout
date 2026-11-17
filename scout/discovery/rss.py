"""RSS / Atom discovery adapter.

Fetches the configured feed_url for a source (via scout.fetch.fetch, so
robots, rate limiting, retries and the time cap all apply), parses the
response with feedparser, and returns one Candidate per entry.

Health values emitted by this adapter:

- ok              — feed fetched and parsed with at least one entry
- redirected      — feed fetched and parsed, and the final URL differs
                    from the configured feed_url
- empty           — feed fetched and parsed, but had zero entries
- not_configured  — no feed_url configured, or the source is ineligible
                    (out_of_scope, duplicate, Australia / New Zealand)
- unreachable     — the fetch failed (any error class); see .reason
- error           — feedparser raised unexpectedly (defensive)
"""
from __future__ import annotations

from typing import Any, Mapping

import feedparser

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


ADAPTER_NAME = "rss"

# Countries outside Codex Scout scope. No candidate may ever be created for
# them, even if a misconfigured source slips through the registry.
_EXCLUDED_COUNTRIES = frozenset({"australia", "new zealand"})


def _published_from_entry(entry: Any) -> str | None:
    """Return an ISO date for a feedparser entry, or None.

    feedparser exposes *_parsed as a struct_time when the feed is well-formed.
    We prefer that because it is pre-parsed and timezone-normalised. Failing
    that, we fall back to the raw string.
    """
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        try:
            struct = entry.get(key)
        except AttributeError:
            struct = None
        if struct:
            try:
                from datetime import date
                return date(
                    struct.tm_year, struct.tm_mon, struct.tm_mday
                ).strftime("%Y-%m-%d")
            except Exception:
                continue
    for key in ("published", "updated", "created"):
        try:
            raw = entry.get(key)
        except AttributeError:
            raw = None
        if raw:
            iso = parse_published_date(raw)
            if iso:
                return iso
    return None


class RssAdapter:
    """Discover new candidates from a source's RSS or Atom feed."""

    name = ADAPTER_NAME

    def discover(
        self,
        source: Mapping[str, Any],
        *,
        rate_limiter: Any,
        session: Any = None,
    ) -> DiscoveryResult:
        source_id = read_field(source, "source_id")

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

        feed_url = read_field(source, "feed_url")
        if not feed_url:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_NOT_CONFIGURED,
                reason="no feed_url configured for this source",
            )

        config = FetchConfig.from_settings()
        doc = fetch(
            feed_url,
            rate_limiter,
            session=session,
            config=config,
            extract_text=False,
        )

        if doc.status != "fetched":
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_UNREACHABLE,
                reason=doc.failure_reason or doc.error_class,
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        try:
            parsed = feedparser.parse(doc.raw_content or b"")
        except Exception as exc:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_ERROR,
                reason=f"feedparser error: {exc}",
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        entries = getattr(parsed, "entries", None) or []
        candidates: list[Candidate] = []
        for entry in entries:
            try:
                url = entry.get("link") or entry.get("id") or ""
                title = entry.get("title") or ""
            except AttributeError:
                continue
            cand = make_candidate(
                source_id=source_id,
                url=url,
                title=title,
                published_at=_published_from_entry(entry),
                discovered_via=ADAPTER_NAME,
            )
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_EMPTY,
                reason="feed parsed but had no usable entries",
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        health = HEALTH_OK
        if doc.final_url and doc.final_url != feed_url:
            health = HEALTH_REDIRECTED

        return DiscoveryResult(
            source_id=source_id,
            health=health,
            candidates=candidates,
            http_status=doc.http_status,
            final_url=doc.final_url,
        )