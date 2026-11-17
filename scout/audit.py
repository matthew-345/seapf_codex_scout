"""Source audit for Codex Scout.

For each source with a URL that is not a duplicate and not out_of_scope:
  - fetch robots.txt and record robots_status (allowed/disallowed/none/unreachable)
  - fetch the source URL following redirects; record http_status and final_url
  - if a supplied feed_url is already set, validate it with feedparser:
        >= 1 entry  -> has_rss = 1, keep feed_url
        fails/empty -> has_rss = 0, add "supplied feed did not parse",
                       never change feed_url or method
  - otherwise discover RSS/Atom feeds (HTML <link> + common paths)
  - discover sitemaps (Sitemap: lines in robots.txt, then /sitemap.xml)
  - suggest a method (rss / sitemap / page_change / manual) only when method
    is NULL and no supplied feed exists
  - set health, last_audited, last_checked
  - write audit_notes only when we set/append to them

Politeness (rule 8):
  - User-Agent "CodexScout/0.1 (SEAPF research; contact: see README)"
  - obey robots.txt (skip fetch when disallowed)
  - 15-second timeout per request
  - at most 1 request per second per host, shared across workers
  - never overwrite hand-set method / feed_url
  - a failed source never crashes the run
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import feedparser
import requests
from bs4 import BeautifulSoup

from scout import urlutil
from scout.log import get_logger

log = get_logger("audit")

USER_AGENT = "CodexScout/0.1 (SEAPF research; contact: see README)"
TIMEOUT_SECONDS = 15
SLOW_THRESHOLD_SECONDS = 5.0
COMMON_FEED_PATHS = ("/feed", "/rss", "/rss.xml", "/atom.xml", "/feeds")

_HEALTH_VALUES = frozenset({"ok", "redirected", "blocked", "unreachable", "slow"})
_ROBOTS_VALUES = frozenset({"allowed", "disallowed", "none", "unreachable"})


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _headers() -> dict[str, str]:
    return {"User-Agent": USER_AGENT}


def append_note(existing: str | None, new_note: str) -> str:
    """Append a note to existing audit_notes, separated by '; '."""
    if not new_note:
        return existing or ""
    existing = (existing or "").strip()
    if not existing:
        return new_note
    return f"{existing}; {new_note}"


# ---------------------------------------------------------------------------
# Per-host rate limiter
# ---------------------------------------------------------------------------

class HostRateLimiter:
    """Serialize requests to the same host with at least min_interval seconds apart.

    Different hosts run in parallel. Callers across threads share one instance.
    """

    def __init__(self, min_interval: float = 1.0) -> None:
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._min_interval = float(min_interval)

    def wait(self, host: str) -> None:
        if not host:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last.get(host, 0.0)
            scheduled = max(now, last + self._min_interval)
            self._last[host] = scheduled
        sleep_for = scheduled - time.monotonic()
        if sleep_for > 0:
            time.sleep(sleep_for)


# ---------------------------------------------------------------------------
# Low-level fetches
# ---------------------------------------------------------------------------

def _fetch_robots(host: str, rate_limiter: HostRateLimiter) -> dict:
    """Return {'status': allowed|none|unreachable, 'sitemaps': list[str], 'text': str}."""
    url = f"https://{host}/robots.txt"
    rate_limiter.wait(host)
    try:
        resp = requests.get(
            url, timeout=TIMEOUT_SECONDS, headers=_headers(), allow_redirects=True
        )
    except requests.RequestException:
        return {"status": "unreachable", "sitemaps": [], "text": ""}

    if resp.status_code == 404 or resp.status_code >= 400:
        return {"status": "none", "sitemaps": [], "text": ""}

    text = resp.text or ""
    sitemaps: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("sitemap:"):
            sm = stripped.split(":", 1)[1].strip()
            if sm:
                sitemaps.append(sm)
    return {"status": "allowed", "sitemaps": sitemaps, "text": text}


def _robots_allows(text: str, url: str) -> bool:
    if not text.strip():
        return True
    try:
        rp = RobotFileParser()
        rp.parse(text.splitlines())
        return rp.can_fetch(USER_AGENT, url)
    except Exception:
        return True


def _fetch_main(url: str, rate_limiter: HostRateLimiter) -> dict:
    """Return {'ok': bool, 'response': Response|None, 'elapsed': float, 'error': str|None}."""
    host = urlutil.derive_domain(url)
    rate_limiter.wait(host)
    start = time.monotonic()
    try:
        resp = requests.get(
            url, timeout=TIMEOUT_SECONDS, headers=_headers(), allow_redirects=True
        )
    except requests.Timeout:
        return {"ok": False, "response": None, "elapsed": 0.0, "error": "timeout"}
    except requests.RequestException as exc:
        return {"ok": False, "response": None, "elapsed": 0.0, "error": str(exc)}
    elapsed = time.monotonic() - start
    return {"ok": True, "response": resp, "elapsed": elapsed, "error": None}


def _determine_health(response: requests.Response, original_url: str, elapsed: float) -> str:
    if response.status_code in (401, 403, 429):
        return "blocked"
    if response.status_code >= 500 or response.status_code == 404:
        return "unreachable"
    final = response.url or ""
    if final and urlutil.normalize_url(final) != urlutil.normalize_url(original_url):
        return "redirected"
    if elapsed > SLOW_THRESHOLD_SECONDS:
        return "slow"
    return "ok"


# ---------------------------------------------------------------------------
# Feed / sitemap discovery
# ---------------------------------------------------------------------------

def _extract_feed_links(html: str, base_url: str) -> list[str]:
    urls: list[str] = []
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:
        return urls
    for link in soup.find_all("link"):
        rel = link.get("rel") or []
        if isinstance(rel, str):
            rel = [rel]
        rel_lower = [str(r).lower() for r in rel]
        type_attr = (link.get("type") or "").lower()
        if "alternate" in rel_lower and (
            "rss" in type_attr or "atom" in type_attr
        ):
            href = link.get("href")
            if href:
                urls.append(urljoin(base_url, href))
    return urls


def _validate_feed_url(candidate: str, rate_limiter: HostRateLimiter) -> bool:
    """Fetch and parse a feed URL. True when the feed parses with >=1 entry."""
    host = urlutil.derive_domain(candidate)
    if not host:
        return False
    rate_limiter.wait(host)
    try:
        resp = requests.get(
            candidate, timeout=TIMEOUT_SECONDS, headers=_headers(), allow_redirects=True
        )
    except requests.RequestException:
        return False
    if resp.status_code != 200:
        return False
    content = (
        resp.content
        if isinstance(resp.content, (bytes, bytearray))
        else (resp.text or "").encode("utf-8", "ignore")
    )
    try:
        parsed = feedparser.parse(content)
    except Exception:
        return False
    return bool(parsed.entries)


def _find_feed(
    html: str, base_url: str, rate_limiter: HostRateLimiter
) -> tuple[str | None, int]:
    """Return (feed_url, has_rss)."""
    candidates = _extract_feed_links(html, base_url)
    for cand in candidates:
        if _validate_feed_url(cand, rate_limiter):
            return cand, 1
    for path in COMMON_FEED_PATHS:
        cand = urljoin(base_url, path)
        if _validate_feed_url(cand, rate_limiter):
            return cand, 1
    return None, 0


def _is_valid_sitemap(url: str, rate_limiter: HostRateLimiter) -> bool:
    host = urlutil.derive_domain(url)
    if not host:
        return False
    rate_limiter.wait(host)
    try:
        resp = requests.get(
            url, timeout=TIMEOUT_SECONDS, headers=_headers(), allow_redirects=True
        )
    except requests.RequestException:
        return False
    if resp.status_code != 200:
        return False
    text = (resp.text or "")[:2000].lower()
    return "<urlset" in text or "<sitemapindex" in text


def _find_sitemap(
    robots_sitemaps: list[str], host: str, rate_limiter: HostRateLimiter
) -> tuple[str | None, int]:
    for sm in robots_sitemaps:
        if _is_valid_sitemap(sm, rate_limiter):
            return sm, 1
    default = f"https://{host}/sitemap.xml"
    if _is_valid_sitemap(default, rate_limiter):
        return default, 1
    return None, 0


# ---------------------------------------------------------------------------
# One source
# ---------------------------------------------------------------------------

def audit_source(
    url: str,
    current_method: str | None,
    current_feed_url: str | None,
    current_audit_notes: str | None,
    rate_limiter: HostRateLimiter,
) -> dict:
    """Audit a single source. Returns a dict of column updates.

    Never raises for network issues; a raised exception would indicate a bug.
    """
    host = urlutil.derive_domain(url)
    now = _utcnow()

    if not url or not host:
        return {
            "robots_status": "unreachable",
            "health": "unreachable",
            "http_status": None,
            "final_url": None,
            "has_rss": 0,
            "has_sitemap": 0,
            "sitemap_url": None,
            "feed_url": current_feed_url,
            "method": current_method or "manual",
            "audit_notes": append_note(current_audit_notes, "No URL to audit."),
            "last_audited": now,
            "last_checked": now,
        }

    # 1) Robots
    robots = _fetch_robots(host, rate_limiter)
    robots_status = robots["status"]
    if robots_status == "allowed" and not _robots_allows(robots["text"], url):
        robots_status = "disallowed"

    if robots_status == "disallowed":
        return {
            "robots_status": "disallowed",
            "health": "blocked",
            "http_status": None,
            "final_url": None,
            "has_rss": 1 if current_feed_url else 0,
            "has_sitemap": 0,
            "sitemap_url": None,
            "feed_url": current_feed_url,
            "method": current_method or "manual",
            "audit_notes": append_note(
                current_audit_notes,
                "robots.txt disallows this URL; not fetched.",
            ),
            "last_audited": now,
            "last_checked": now,
        }

    # 2) Main URL
    main = _fetch_main(url, rate_limiter)
    if not main["ok"]:
        return {
            "robots_status": robots_status,
            "health": "unreachable",
            "http_status": None,
            "final_url": None,
            "has_rss": 1 if current_feed_url else 0,
            "has_sitemap": 0,
            "sitemap_url": None,
            "feed_url": current_feed_url,
            "method": current_method or "manual",
            "audit_notes": append_note(
                current_audit_notes, f"Fetch failed: {main['error']}"
            ),
            "last_audited": now,
            "last_checked": now,
        }

    response: requests.Response = main["response"]  # type: ignore[assignment]
    elapsed = main["elapsed"]
    health = _determine_health(response, url, elapsed)

    # 3) Feeds.
    #
    # If a feed_url is already set (hand-supplied, or set by an import from a
    # Feed column), validate it. Never overwrite it. If the supplied feed
    # fails to parse, record has_rss=0 and note the fact, but leave feed_url
    # AND method untouched.
    #
    # Otherwise try to discover a feed from the page itself.
    notes_update = current_audit_notes
    supplied_feed_failed = False
    if current_feed_url:
        if _validate_feed_url(current_feed_url, rate_limiter):
            has_rss = 1
        else:
            has_rss = 0
            supplied_feed_failed = True
            notes_update = append_note(
                notes_update, "supplied feed did not parse"
            )
        found_feed_url: str | None = current_feed_url
    else:
        found_feed_url, has_rss = _find_feed(
            response.text or "", response.url or url, rate_limiter
        )

    # 4) Sitemap
    sitemap_url, has_sitemap = _find_sitemap(
        robots["sitemaps"], host, rate_limiter
    )

    # 5) Suggest a method only when the DB has none AND we are not preserving
    # a supplied (possibly broken) feed.  A supplied feed that failed is a
    # strong signal the user wants method to stay where it is.
    method_update = current_method
    if supplied_feed_failed:
        pass  # do not touch method
    elif not current_method:
        if has_rss:
            method_update = "rss"
        elif has_sitemap:
            method_update = "sitemap"
        elif health in ("ok", "redirected", "slow"):
            method_update = "page_change"
        else:
            method_update = "manual"
        notes_update = append_note(
            notes_update, f"Suggested method: {method_update}."
        )

    return {
        "robots_status": robots_status,
        "health": health,
        "http_status": response.status_code,
        "final_url": response.url or url,
        "has_rss": has_rss,
        "has_sitemap": has_sitemap,
        "sitemap_url": sitemap_url,
        "feed_url": found_feed_url if not current_feed_url else current_feed_url,
        "method": method_update,
        "audit_notes": notes_update,
        "last_audited": now,
        "last_checked": now,
    }