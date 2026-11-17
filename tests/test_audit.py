"""Tests for scout.audit. No network — requests.get is patched.

Uses pytest's built-in `monkeypatch` fixture (no pytest-mock dependency).
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
import requests

from scout import audit
from scout import db as scout_db


# ---------------------------------------------------------------------------
# Fake Response + mock helpers
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        text: str = "",
        url: str = "",
        content: bytes | None = None,
        headers: dict | None = None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self.url = url
        self.content = content if content is not None else text.encode("utf-8")
        self.headers = headers or {}


def make_fake_get(responses_by_url: dict):
    """responses_by_url: url -> FakeResponse | Exception."""

    def fake_get(url, **kwargs):
        if url in responses_by_url:
            item = responses_by_url[url]
            if isinstance(item, Exception):
                raise item
            return item
        raise requests.RequestException(f"unmocked URL: {url}")

    return fake_get


RSS_FEED = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <link>https://example.gov.bn/</link>
    <description>Test</description>
    <item><title>Item 1</title><link>https://example.gov.bn/1</link></item>
  </channel>
</rss>
"""

SITEMAP_XML = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://example.gov.bn/</loc></url>
</urlset>
"""

HTML_WITH_RSS_LINK = """
<html><head>
<link rel="alternate" type="application/rss+xml" title="RSS" href="/feed.xml">
</head><body><h1>Home</h1></body></html>
"""

HTML_NO_RSS = """
<html><head><title>Home</title></head><body><h1>Home</h1></body></html>
"""


@pytest.fixture
def database(tmp_path: Path):
    db_path = tmp_path / "codex.db"
    with scout_db.Database(db_path) as d:
        yield d


@pytest.fixture
def no_sleep(monkeypatch):
    """Replace time.sleep with a no-op so tests do not actually wait."""
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


# ---------------------------------------------------------------------------
# HostRateLimiter
# ---------------------------------------------------------------------------

def test_rate_limiter_serializes_same_host(monkeypatch, no_sleep) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    rl = audit.HostRateLimiter(min_interval=1.0)
    rl.wait("a.com")
    assert rl._last["a.com"] == 100.0
    rl.wait("a.com")
    assert rl._last["a.com"] == 101.0


def test_rate_limiter_different_hosts_independent(monkeypatch, no_sleep) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    rl = audit.HostRateLimiter(min_interval=1.0)
    rl.wait("a.com")
    rl.wait("b.com")
    assert rl._last["a.com"] == 100.0
    assert rl._last["b.com"] == 100.0


# ---------------------------------------------------------------------------
# The audit function — discovery path (no supplied feed)
# ---------------------------------------------------------------------------

def test_audit_page_with_rss_link(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/"
    feed_url = "https://example.gov.bn/feed.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_WITH_RSS_LINK, url=main_url),
            feed_url: FakeResponse(
                200, RSS_FEED, url=feed_url,
                content=RSS_FEED.encode("utf-8"),
            ),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["robots_status"] == "none"
    assert result["health"] == "ok"
    assert result["has_rss"] == 1
    assert result["feed_url"] == feed_url
    assert result["method"] == "rss"
    assert "Suggested method: rss." in (result["audit_notes"] or "")


def test_audit_page_with_sitemap_only(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/"
    sm_url = "https://example.gov.bn/sitemap.xml"
    robots_text = f"User-agent: *\nAllow: /\nSitemap: {sm_url}\n"

    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(200, robots_text),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            sm_url: FakeResponse(200, SITEMAP_XML, url=sm_url),
            "https://example.gov.bn/feed": FakeResponse(404),
            "https://example.gov.bn/rss": FakeResponse(404),
            "https://example.gov.bn/rss.xml": FakeResponse(404),
            "https://example.gov.bn/atom.xml": FakeResponse(404),
            "https://example.gov.bn/feeds": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["robots_status"] == "allowed"
    assert result["has_rss"] == 0
    assert result["has_sitemap"] == 1
    assert result["sitemap_url"] == sm_url
    assert result["method"] == "sitemap"


def test_audit_404_main_url(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(404, "Not Found", url=main_url),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["health"] == "unreachable"
    assert result["http_status"] == 404
    assert result["has_rss"] == 0
    assert result["has_sitemap"] == 0
    assert result["method"] == "manual"


def test_audit_timeout(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: requests.Timeout("timed out"),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["health"] == "unreachable"
    assert result["http_status"] is None
    assert "Fetch failed: timeout" in (result["audit_notes"] or "")


def test_audit_hand_set_method_never_overwritten(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            "https://example.gov.bn/feed": FakeResponse(404),
            "https://example.gov.bn/rss": FakeResponse(404),
            "https://example.gov.bn/rss.xml": FakeResponse(404),
            "https://example.gov.bn/atom.xml": FakeResponse(404),
            "https://example.gov.bn/feeds": FakeResponse(404),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method="rss",
        current_feed_url=None,
        current_audit_notes="Hand note.",
        rate_limiter=rl,
    )
    assert result["method"] == "rss"
    assert "Suggested method" not in (result["audit_notes"] or "")
    assert "Hand note." in (result["audit_notes"] or "")


def test_audit_robots_disallowed(monkeypatch, no_sleep) -> None:
    main_url = "https://example.gov.bn/secret"
    robots_text = "User-agent: *\nDisallow: /\n"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(200, robots_text),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["robots_status"] == "disallowed"
    assert result["health"] == "blocked"
    assert "robots.txt disallows" in (result["audit_notes"] or "")


def test_audit_redirect_detected(monkeypatch, no_sleep) -> None:
    original = "https://example.gov.bn/"
    redirected_to = "https://example.gov.bn/home"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            original: FakeResponse(200, HTML_NO_RSS, url=redirected_to),
            "https://example.gov.bn/feed": FakeResponse(404),
            "https://example.gov.bn/rss": FakeResponse(404),
            "https://example.gov.bn/rss.xml": FakeResponse(404),
            "https://example.gov.bn/atom.xml": FakeResponse(404),
            "https://example.gov.bn/feeds": FakeResponse(404),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=original,
        current_method="page_change",
        current_feed_url=None,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["health"] == "redirected"
    assert result["final_url"] == redirected_to
    assert result["method"] == "page_change"


# ---------------------------------------------------------------------------
# Supplied-feed validation (Task 5)
# ---------------------------------------------------------------------------

def test_audit_hand_set_feed_url_never_overwritten(monkeypatch, no_sleep) -> None:
    """A good supplied feed is preserved and reported as has_rss=1."""
    main_url = "https://example.gov.bn/"
    hand_feed = "https://example.gov.bn/custom.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            hand_feed: FakeResponse(
                200, RSS_FEED, url=hand_feed,
                content=RSS_FEED.encode("utf-8"),
            ),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method="rss",
        current_feed_url=hand_feed,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["feed_url"] == hand_feed
    assert result["has_rss"] == 1
    assert result["method"] == "rss"
    assert "supplied feed did not parse" not in (result["audit_notes"] or "")


def test_audit_good_supplied_feed_marks_has_rss_1(
    monkeypatch, no_sleep
) -> None:
    """A supplied feed that parses with >=1 entry sets has_rss=1."""
    main_url = "https://example.gov.bn/"
    supplied_feed = "https://example.gov.bn/custom.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            supplied_feed: FakeResponse(
                200, RSS_FEED, url=supplied_feed,
                content=RSS_FEED.encode("utf-8"),
            ),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method="rss",
        current_feed_url=supplied_feed,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["has_rss"] == 1
    assert result["feed_url"] == supplied_feed
    assert result["method"] == "rss"
    assert "supplied feed did not parse" not in (result["audit_notes"] or "")


def test_audit_bad_supplied_feed_keeps_feed_url_and_notes_it(
    monkeypatch, no_sleep
) -> None:
    """A supplied feed that fails to parse keeps feed_url + method, gets a note."""
    main_url = "https://example.gov.bn/"
    supplied_feed = "https://example.gov.bn/custom.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            supplied_feed: FakeResponse(404, "Not Found", url=supplied_feed),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method="rss",
        current_feed_url=supplied_feed,
        current_audit_notes="Hand note.",
        rate_limiter=rl,
    )
    # has_rss reflects reality; feed_url and method are preserved.
    assert result["has_rss"] == 0
    assert result["feed_url"] == supplied_feed
    assert result["method"] == "rss"
    # Note added; existing note preserved; no method suggestion added.
    notes = result["audit_notes"] or ""
    assert "supplied feed did not parse" in notes
    assert "Hand note." in notes
    assert "Suggested method" not in notes


def test_audit_bad_supplied_feed_does_not_flip_null_method(
    monkeypatch, no_sleep
) -> None:
    """A bad supplied feed must not silently set a NULL method to page_change/manual."""
    main_url = "https://example.gov.bn/"
    supplied_feed = "https://example.gov.bn/custom.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_NO_RSS, url=main_url),
            supplied_feed: FakeResponse(500, "error", url=supplied_feed),
            "https://example.gov.bn/sitemap.xml": FakeResponse(404),
        }),
    )
    rl = audit.HostRateLimiter(min_interval=1.0)
    result = audit.audit_source(
        url=main_url,
        current_method=None,
        current_feed_url=supplied_feed,
        current_audit_notes=None,
        rate_limiter=rl,
    )
    assert result["has_rss"] == 0
    assert result["feed_url"] == supplied_feed
    assert result["method"] is None
    assert "supplied feed did not parse" in (result["audit_notes"] or "")
    assert "Suggested method" not in (result["audit_notes"] or "")


# ---------------------------------------------------------------------------
# End-to-end CLI
# ---------------------------------------------------------------------------

def test_cli_updates_db_and_writes_reports(
    monkeypatch, no_sleep, tmp_path: Path
) -> None:
    main_url = "https://example.gov.bn/"
    feed_url = "https://example.gov.bn/feed.xml"
    monkeypatch.setattr(
        requests,
        "get",
        make_fake_get({
            "https://example.gov.bn/robots.txt": FakeResponse(404),
            main_url: FakeResponse(200, HTML_WITH_RSS_LINK, url=main_url),
            feed_url: FakeResponse(
                200, RSS_FEED, url=feed_url,
                content=RSS_FEED.encode("utf-8"),
            ),
        }),
    )

    db_path = tmp_path / "codex.db"
    with scout_db.Database(db_path) as database:
        database.insert("sources", {"name": "Test Source", "url": main_url})

    # Point the CLI at the tmp paths (without touching scout.db.Database).
    import tools.audit_sources as cli

    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "AUDIT_REPORT_PATH", tmp_path / "audit_report.csv")
    monkeypatch.setattr(cli, "UNREACHABLE_PATH", tmp_path / "unreachable_sources.csv")
    monkeypatch.setattr(scout_db, "DEFAULT_DB_PATH", db_path)

    rc = cli.main(["--workers", "1"])
    assert rc == 0

    with scout_db.Database(db_path) as database:
        row = database.query("SELECT * FROM sources WHERE name='Test Source'")[0]
    assert row["health"] == "ok"
    assert row["has_rss"] == 1
    assert row["feed_url"] == feed_url
    assert row["method"] == "rss"
    assert row["last_audited"]

    report = (tmp_path / "audit_report.csv").read_text(encoding="utf-8-sig")
    assert "source_id" in report
    assert "Test Source" in report
    assert "rss" in report

    unreachable = (tmp_path / "unreachable_sources.csv").read_text(encoding="utf-8-sig")
    assert "source_id" in unreachable
    assert "Test Source" not in unreachable