"""Tests for Part 5: discovery adapters, prefilter, pipeline, run CLI.

Network is mocked by replacing requests.Session with an in-memory fake.
Time-based sleeps (rate limiter, retry backoff) are no-ops for the duration
of each test, so no real wall-clock waits happen.
"""
from __future__ import annotations

import gzip
import json
from datetime import date
from pathlib import Path

import pytest
import requests

from scout import pipeline as pipeline_mod
from scout.config import REPO_ROOT
from scout.db import Database
from scout.discovery.base import (
    Candidate,
    DiscoveryResult,
    is_duplicate,
    is_eligible,
    is_out_of_scope,
    make_candidate,
    parse_published_date,
    read_field,
    source_country,
    source_flags,
    source_tier,
)
from scout.discovery.page_change import PageChangeAdapter
from scout.discovery.rss import RssAdapter
from scout.discovery.sitemap import SitemapAdapter
from scout.discovery.url_inbox import (
    UrlInboxAdapter,
    append_urls,
    clear_inbox,
)
from scout.fetch import HostRateLimiter
from scout.prefilter import (
    REASON_DUPLICATE_IN_RUN,
    REASON_DUPLICATE_OF_EXISTING,
    REASON_NO_POLICY_WORDS,
    REASON_OUT_OF_SCOPE_COUNTRY,
    REASON_OUTSIDE_LOOKBACK,
    REASON_OVER_SOURCE_CAP,
    REASON_SOURCE_IS_DUPLICATE,
    REASON_SOURCE_OUT_OF_SCOPE,
    REASON_UNDATED_NOT_GAZETTE,
    REASON_URL_PATTERN_SKIP,
    PrefilterDecision,
    count_reasons,
    flatten_policy_words,
    prefilter,
)


# ---------------------------------------------------------------------------
# Fake HTTP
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


class FakeSession:
    """Session-like object. Routes each URL to a preset FakeResponse or
    Exception, or to a list of those (for retry scenarios)."""

    def __init__(self, responses: dict, calls: list[str]) -> None:
        self.responses = responses
        self.calls = calls

    def get(self, url, **kwargs):
        self.calls.append(url)
        item = self.responses.get(url)
        if item is None:
            raise requests.RequestException(f"unmocked URL: {url}")
        if isinstance(item, list):
            if not item:
                raise requests.RequestException(f"exhausted: {url}")
            item = item.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fake_http(monkeypatch):
    """Replace requests.Session globally; provide a responses map.

    Every scout.fetch.fetch() call creates requests.Session(), which our
    patched factory redirects to a FakeSession that shares the responses
    dict. Time.sleep is a no-op so no real waits happen.
    """
    responses: dict = {}
    calls: list[str] = []

    def _factory(*args, **kwargs):
        return FakeSession(responses, calls)

    import time as _time
    monkeypatch.setattr(requests, "Session", _factory)
    monkeypatch.setattr(_time, "sleep", lambda _s: None)

    # Make trafilatura return enough text to pass fetch's 50-char gate.
    import scout.fetch as fetch_mod
    monkeypatch.setattr(
        fetch_mod.trafilatura,
        "extract",
        lambda html, **kw: (
            "The government has issued a policy document that says a lot. " * 3
        ),
    )

    return responses


@pytest.fixture
def rate_limiter() -> HostRateLimiter:
    """A real HostRateLimiter with zero interval, so no waiting happens."""
    return HostRateLimiter(min_interval=0.0)


def _html(text: str, url: str = "https://example.gov.bn/page") -> FakeResponse:
    return FakeResponse(
        200,
        text=f"<html><body><article>{text}</article></body></html>",
        url=url,
        headers={"Content-Type": "text/html; charset=utf-8"},
    )


def _robots_none(host: str = "example.gov.bn") -> FakeResponse:
    return FakeResponse(404, text="", url=f"https://{host}/robots.txt")


RSS_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
<channel>
<title>Feed</title>
<item><title>Decree 123 issued</title><link>https://example.gov.bn/a</link></item>
<item><title>New regulation passed</title><link>https://example.gov.bn/b</link></item>
</channel>
</rss>"""

SITEMAP_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<url><loc>https://example.gov.bn/a</loc><lastmod>2026-11-10</lastmod></url>
<url><loc>https://example.gov.bn/b</loc></url>
</urlset>"""

SITEMAP_INDEX = b"""<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>https://example.gov.bn/sitemap-child.xml</loc></sitemap>
</sitemapindex>"""


# ===========================================================================
# scout/discovery/base.py
# ===========================================================================

def test_read_field_dict() -> None:
    assert read_field({"a": 1}, "a") == 1
    assert read_field({"a": None}, "a", 42) == 42
    assert read_field({}, "missing", "fallback") == "fallback"


def test_source_flags_handles_missing_and_empty() -> None:
    assert source_flags({}) == []
    assert source_flags({"flags": ""}) == []
    assert source_flags({"flags": "out_of_scope, no_url"}) == [
        "out_of_scope", "no_url",
    ]


def test_is_out_of_scope_and_duplicate() -> None:
    assert is_out_of_scope({"flags": "out_of_scope"}) is True
    assert is_out_of_scope({"flags": ""}) is False
    assert is_duplicate({"is_duplicate_of": 5}) is True
    assert is_duplicate({"is_duplicate_of": None}) is False


def test_is_eligible() -> None:
    assert is_eligible({"flags": ""}) is True
    assert is_eligible({"flags": "out_of_scope"}) is False
    assert is_eligible({"is_duplicate_of": 1}) is False


def test_source_tier_prefers_confirmed() -> None:
    assert source_tier({"tier": "1", "tier_suggested": "3"}) == "1"
    assert source_tier({"tier": None, "tier_suggested": "2"}) == "2"
    assert source_tier({}) is None


def test_source_country() -> None:
    assert source_country({"country": "Brunei"}) == "Brunei"
    assert source_country({"country": None}) is None


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2026-11-10", "2026-11-10"),
        ("2026-11-10T12:34:56Z", "2026-11-10"),
        ("2026-11-10T12:34:56+00:00", "2026-11-10"),
        ("garbage", None),
        ("", None),
        (None, None),
        (date(2026, 11, 10), "2026-11-10"),
    ],
)
def test_parse_published_date(value, expected) -> None:
    assert parse_published_date(value) == expected


def test_make_candidate_returns_none_for_empty_url() -> None:
    assert make_candidate(1, "", "title", None, "rss") is None
    assert make_candidate(1, "   ", "title", None, "rss") is None
    c = make_candidate(1, "https://x.gov/", "t", "2026-01-01", "rss")
    assert c is not None
    assert c.url == "https://x.gov/"
    assert c.title == "t"


def test_candidate_canonical_url_strips_utm() -> None:
    c = Candidate(
        source_id=1,
        url="https://x.gov/a?utm_source=news&utm_medium=email&utm_campaign=x&keep=1",
        title="t", published_at=None, discovered_via="rss",
    )
    assert "utm_source" not in c.canonical_url
    assert "utm_medium" not in c.canonical_url
    assert "utm_campaign" not in c.canonical_url
    assert "keep=1" in c.canonical_url


def test_discovery_result_to_dict() -> None:
    c = Candidate(1, "https://x.gov/a", "t", None, "rss")
    r = DiscoveryResult(source_id=1, health="ok", candidates=[c])
    d = r.to_dict()
    assert d["health"] == "ok"
    assert d["source_id"] == 1
    assert d["candidates"][0]["url"] == "https://x.gov/a"


# ===========================================================================
# scout/discovery/rss.py
# ===========================================================================

def test_rss_happy_path(fake_http, rate_limiter) -> None:
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/feed.xml"] = FakeResponse(
        200, content=RSS_XML, url="https://example.gov.bn/feed.xml",
        headers={"Content-Type": "application/rss+xml"},
    )
    source = {
        "source_id": 1, "url": "https://example.gov.bn/",
        "feed_url": "https://example.gov.bn/feed.xml",
        "method": "rss", "tier": "1", "country": "Brunei",
        "flags": "",
    }
    result = RssAdapter().discover(source, rate_limiter=rate_limiter)
    assert result.health == "ok"
    assert len(result.candidates) == 2
    assert result.candidates[0].discovered_via == "rss"
    assert result.candidates[0].source_id == 1
    assert result.candidates[0].title == "Decree 123 issued"


def test_rss_no_feed_url() -> None:
    result = RssAdapter().discover(
        {"source_id": 1, "url": "https://x.gov/", "flags": ""},
        rate_limiter=None,
    )
    assert result.health == "not_configured"
    assert "feed_url" in (result.reason or "")


def test_rss_out_of_scope_source() -> None:
    result = RssAdapter().discover(
        {
            "source_id": 1, "url": "https://x.gov/",
            "feed_url": "https://x.gov/feed", "flags": "out_of_scope",
        },
        rate_limiter=None,
    )
    assert result.health == "not_configured"
    assert "out_of_scope" in (result.reason or "").lower()


def test_rss_australia_country() -> None:
    result = RssAdapter().discover(
        {
            "source_id": 1, "url": "https://x.gov/",
            "feed_url": "https://x.gov/feed", "country": "Australia",
            "flags": "",
        },
        rate_limiter=None,
    )
    assert result.health == "not_configured"
    assert "australia" in (result.reason or "").lower()


def test_rss_fetch_404(fake_http, rate_limiter) -> None:
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/feed.xml"] = FakeResponse(
        404, text="Not Found", url="https://example.gov.bn/feed.xml",
    )
    result = RssAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "feed_url": "https://example.gov.bn/feed.xml",
            "method": "rss", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "unreachable"
    assert result.http_status == 404


def test_rss_empty_feed(fake_http, rate_limiter) -> None:
    empty_rss = (
        b'<?xml version="1.0"?><rss version="2.0"><channel>'
        b"<title>x</title></channel></rss>"
    )
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/feed.xml"] = FakeResponse(
        200, content=empty_rss, url="https://example.gov.bn/feed.xml",
        headers={"Content-Type": "application/rss+xml"},
    )
    result = RssAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "feed_url": "https://example.gov.bn/feed.xml",
            "method": "rss", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "empty"


# ===========================================================================
# scout/discovery/sitemap.py
# ===========================================================================

def test_sitemap_flat_urlset(fake_http, rate_limiter) -> None:
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/sitemap.xml"] = FakeResponse(
        200, content=SITEMAP_XML, url="https://example.gov.bn/sitemap.xml",
        headers={"Content-Type": "application/xml"},
    )
    result = SitemapAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "sitemap_url": "https://example.gov.bn/sitemap.xml",
            "method": "sitemap", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "ok"
    assert len(result.candidates) == 2
    assert result.candidates[0].published_at == "2026-11-10"
    assert result.candidates[1].published_at is None
    assert result.candidates[0].discovered_via == "sitemap"


def test_sitemap_index_aggregates_children(fake_http, rate_limiter) -> None:
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/sitemap.xml"] = FakeResponse(
        200, content=SITEMAP_INDEX, url="https://example.gov.bn/sitemap.xml",
    )
    fake_http["https://example.gov.bn/sitemap-child.xml"] = FakeResponse(
        200, content=SITEMAP_XML,
        url="https://example.gov.bn/sitemap-child.xml",
    )
    result = SitemapAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "sitemap_url": "https://example.gov.bn/sitemap.xml",
            "method": "sitemap", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "ok"
    assert len(result.candidates) == 2


def test_sitemap_gzipped(fake_http, rate_limiter) -> None:
    gz = gzip.compress(SITEMAP_XML)
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/sitemap.xml.gz"] = FakeResponse(
        200, content=gz, url="https://example.gov.bn/sitemap.xml.gz",
    )
    result = SitemapAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "sitemap_url": "https://example.gov.bn/sitemap.xml.gz",
            "method": "sitemap", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "ok"
    assert len(result.candidates) == 2


def test_sitemap_xml_parse_error(fake_http, rate_limiter) -> None:
    fake_http[_robots_none().url] = _robots_none()
    fake_http["https://example.gov.bn/sitemap.xml"] = FakeResponse(
        200, text="<not-valid-xml", url="https://example.gov.bn/sitemap.xml",
    )
    result = SitemapAdapter().discover(
        {
            "source_id": 1, "url": "https://example.gov.bn/",
            "sitemap_url": "https://example.gov.bn/sitemap.xml",
            "method": "sitemap", "flags": "",
        },
        rate_limiter=rate_limiter,
    )
    assert result.health == "error"
    assert "XML parse" in (result.reason or "")


def test_sitemap_no_url() -> None:
    result = SitemapAdapter().discover(
        {"source_id": 1, "url": "https://x.gov/", "flags": ""},
        rate_limiter=None,
    )
    assert result.health == "not_configured"


# ===========================================================================
# scout/discovery/url_inbox.py
# ===========================================================================

def test_inbox_file_missing(tmp_path: Path) -> None:
    adapter = UrlInboxAdapter(inbox_path=tmp_path / "nope.txt")
    result = adapter.discover()
    assert result.health == "not_configured"


def test_inbox_happy(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text(
        "https://example.gov.bn/a\nhttps://example.gov.bn/b\n",
        encoding="utf-8",
    )
    result = UrlInboxAdapter(inbox_path=inbox).discover()
    assert result.health == "ok"
    assert len(result.candidates) == 2
    assert all(c.source_id is None for c in result.candidates)
    assert all(c.discovered_via == "inbox" for c in result.candidates)


def test_inbox_comments_and_blanks_skipped(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text(
        "# comment\n\nhttps://example.gov.bn/a\n   \n# another\n",
        encoding="utf-8",
    )
    result = UrlInboxAdapter(inbox_path=inbox).discover()
    assert result.health == "ok"
    assert len(result.candidates) == 1


def test_inbox_non_http_skipped(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text(
        "ftp://example.gov.bn/a\nnot-a-url\nhttps://example.gov.bn/ok\n",
        encoding="utf-8",
    )
    result = UrlInboxAdapter(inbox_path=inbox).discover()
    assert result.health == "ok"
    assert len(result.candidates) == 1
    assert result.candidates[0].url == "https://example.gov.bn/ok"


def test_inbox_dedup_by_canonical(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text(
        "https://example.gov.bn/a\nhttps://example.gov.bn/a?utm_source=x\n",
        encoding="utf-8",
    )
    result = UrlInboxAdapter(inbox_path=inbox).discover()
    assert result.health == "ok"
    assert len(result.candidates) == 1


def test_inbox_only_comments_is_empty(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text("# only a comment\n", encoding="utf-8")
    result = UrlInboxAdapter(inbox_path=inbox).discover()
    assert result.health == "empty"


def test_append_urls_dedups_and_writes(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    n = append_urls(
        ["https://example.gov.bn/a", "https://example.gov.bn/a?utm_source=x"],
        inbox_path=inbox,
    )
    assert n == 1
    assert inbox.read_text(encoding="utf-8").strip() == "https://example.gov.bn/a"


def test_clear_inbox(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text("https://example.gov.bn/a\n", encoding="utf-8")
    assert clear_inbox(inbox_path=inbox) is True
    assert not inbox.exists()
    assert clear_inbox(inbox_path=inbox) is False


# ===========================================================================
# scout/discovery/page_change.py
# ===========================================================================

def _page(url: str, *links: tuple[str, str]) -> FakeResponse:
    anchors = "".join(f'<a href="{h}">{t}</a>' for h, t in links)
    return FakeResponse(
        200,
        text=f"<html><body>{anchors}</body></html>",
        url=url,
        headers={"Content-Type": "text/html"},
    )


def test_page_change_first_run_baseline_only(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    """Config flag is true by default: first run records baseline, returns
    zero candidates, health 'baseline', state file written."""
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(
        page_url,
        ("/a", "Policy A"),
        ("/b", "Policy B"),
        ("/c", "Policy C"),
    )
    adapter = PageChangeAdapter(state_dir=tmp_path)
    result = adapter.discover(
        {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"},
        rate_limiter=rate_limiter,
    )
    assert result.health == "baseline"
    assert result.candidates == []
    assert "baseline" in (result.reason or "").lower()
    # State file must exist after the baseline run.
    assert (tmp_path / "1.json").exists()


def test_page_change_second_run_returns_only_new_links(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    """Runs the adapter twice: first run baseline (empty), second run with a
    changed page returns only the new link."""
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/b", "Policy B"),
    )
    adapter = PageChangeAdapter(state_dir=tmp_path)
    source = {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"}

    baseline = adapter.discover(source, rate_limiter=rate_limiter)
    assert baseline.health == "baseline"
    assert baseline.candidates == []

    # Change the page: remove /b, add /c.
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/c", "Policy C"),
    )
    second = adapter.discover(source, rate_limiter=rate_limiter)
    assert second.health == "ok"
    assert len(second.candidates) == 1
    assert second.candidates[0].url.endswith("/c")


def test_page_change_first_run_all_links_when_baseline_disabled(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    """With baseline_only explicitly False, first run returns every current
    link (legacy behaviour)."""
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/b", "Policy B"),
    )
    adapter = PageChangeAdapter(state_dir=tmp_path, baseline_only=False)
    result = adapter.discover(
        {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"},
        rate_limiter=rate_limiter,
    )
    assert result.health == "ok"
    assert len(result.candidates) == 2


def test_page_change_no_changes(fake_http, tmp_path: Path, rate_limiter) -> None:
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/b", "Policy B"),
    )
    adapter = PageChangeAdapter(state_dir=tmp_path)
    source = {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"}

    first = adapter.discover(source, rate_limiter=rate_limiter)
    assert first.health == "baseline"

    second = adapter.discover(source, rate_limiter=rate_limiter)
    assert second.health == "empty"
    assert "no changes" in (second.reason or "").lower()


def test_page_change_only_new_links(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/b", "Policy B"),
    )
    adapter = PageChangeAdapter(state_dir=tmp_path)
    source = {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"}

    baseline = adapter.discover(source, rate_limiter=rate_limiter)
    assert baseline.health == "baseline"

    # Page changes: /b removed, /c added.
    fake_http[page_url] = _page(
        page_url, ("/a", "Policy A"), ("/c", "Policy C"),
    )
    second = adapter.discover(source, rate_limiter=rate_limiter)
    assert second.health == "ok"
    assert len(second.candidates) == 1
    assert second.candidates[0].url.endswith("/c")


def test_page_change_skips_javascript_links(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(page_url, ("/a", "Baseline A"))
    adapter = PageChangeAdapter(state_dir=tmp_path)
    source = {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"}

    baseline = adapter.discover(source, rate_limiter=rate_limiter)
    assert baseline.health == "baseline"

    fake_http[page_url] = _page(
        page_url,
        ("javascript:void(0)", "Bad"),
        ("#fragment", "Fragment"),
        ("mailto:a@b.c", "Mail"),
        ("/real", "Real"),
    )
    result = adapter.discover(source, rate_limiter=rate_limiter)
    assert result.health == "ok"
    urls = [c.url for c in result.candidates]
    assert urls == ["https://example.gov.bn/real"]


def test_page_change_self_link_skipped(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    page_url = "https://example.gov.bn/home"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _page(page_url, ("/a", "Baseline A"))
    adapter = PageChangeAdapter(state_dir=tmp_path)
    source = {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"}
    adapter.discover(source, rate_limiter=rate_limiter)

    fake_http[page_url] = _page(
        page_url,
        (page_url, "Home"),
        ("/real", "Real"),
    )
    result = adapter.discover(source, rate_limiter=rate_limiter)
    assert result.health == "ok"
    urls = [c.url for c in result.candidates]
    assert urls == ["https://example.gov.bn/real"]


def test_page_change_fetch_fails(
    fake_http, tmp_path: Path, rate_limiter
) -> None:
    page_url = "https://example.gov.bn/"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = FakeResponse(404, text="Not Found", url=page_url)
    adapter = PageChangeAdapter(state_dir=tmp_path)
    result = adapter.discover(
        {"source_id": 1, "url": page_url, "flags": "", "method": "page_change"},
        rate_limiter=rate_limiter,
    )
    assert result.health == "unreachable"


# ===========================================================================
# scout/prefilter.py
# ===========================================================================

def test_flatten_policy_words() -> None:
    cfg = {
        "languages": {
            "en": ["decree", "regulation"],
            "id": ["peraturan"],
        }
    }
    words = flatten_policy_words(cfg)
    assert words == {"decree", "regulation", "peraturan"}


def test_prefilter_tier1_bypasses_headline_filter() -> None:
    cand = Candidate(
        1, "https://x.gov/a", "sports team wins", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "country": "Brunei", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is True


def test_prefilter_tier3_requires_policy_word() -> None:
    good = Candidate(
        1, "https://x.gov/a", "New decree issued", "2026-11-10", "rss",
    )
    bad = Candidate(
        1, "https://x.gov/b", "Sports team wins", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [good, bad],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "3", "country": "Brunei", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is True
    assert decisions[1].keep is False
    assert decisions[1].reason == REASON_NO_POLICY_WORDS


def test_prefilter_tier_empty_applies_headline_filter() -> None:
    """When tier and tier_suggested are both empty, the headline filter
    applies (stricter fail-safe). Pin that behaviour."""
    cand = Candidate(
        1, "https://x.gov/a", "sports team wins", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {
                "tier": None, "tier_suggested": None,
                "country": "Brunei", "flags": "",
                "type": "Official Gazette",
            },
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=("gazette",),
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == REASON_NO_POLICY_WORDS


def test_prefilter_out_of_scope_source() -> None:
    cand = Candidate(1, "https://x.gov/a", "decree issued", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"flags": "out_of_scope"}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == REASON_SOURCE_OUT_OF_SCOPE


def test_prefilter_duplicate_source() -> None:
    cand = Candidate(1, "https://x.gov/a", "decree issued", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"is_duplicate_of": 5, "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].reason == REASON_SOURCE_IS_DUPLICATE


def test_prefilter_australia_country() -> None:
    cand = Candidate(1, "https://x.gov/a", "decree issued", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"country": "Australia", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].reason == REASON_OUT_OF_SCOPE_COUNTRY


def test_prefilter_duplicate_in_run() -> None:
    a = Candidate(1, "https://x.gov/a", "decree", "2026-11-10", "rss")
    b = Candidate(
        2, "https://x.gov/a?utm_source=n", "decree 2", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [a, b],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "flags": ""},
            2: {"tier": "1", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is True
    assert decisions[1].reason == REASON_DUPLICATE_IN_RUN


def test_prefilter_duplicate_of_existing() -> None:
    from scout.urlutil import normalize_url
    existing = {normalize_url("https://x.gov/a")}
    cand = Candidate(1, "https://x.gov/a", "decree", "2026-11-10", "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=existing,
        sources_by_id={1: {"tier": "1", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].reason == REASON_DUPLICATE_OF_EXISTING


def test_prefilter_outside_lookback() -> None:
    cand = Candidate(1, "https://x.gov/a", "decree", "2020-01-01", "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"tier": "1", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].reason == REASON_OUTSIDE_LOOKBACK


def test_prefilter_undated_gazette_source_is_kept() -> None:
    cand = Candidate(1, "https://x.gov/a", "decree", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "type": "Official Gazette", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=(
            "gazette", "legislative", "legislation", "legal", "regulatory",
        ),
    )
    assert decisions[0].keep is True


def test_prefilter_undated_non_gazette_dropped() -> None:
    """N1: Tier 1 undated non-gazette is now KEPT. To preserve this test's
    intent, exercise the same behaviour at Tier 2 where the gazette-type
    gate still decides."""
    cand = Candidate(1, "https://x.gov/a", "decree", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "2", "type": "Government Ministry", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=(
            "gazette", "legislative", "legislation", "legal", "regulatory",
        ),
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == REASON_UNDATED_NOT_GAZETTE


def test_prefilter_gazette_keyword_whole_word_positive() -> None:
    """Legal/Regulatory Monitor matches 'legal' and 'regulatory'."""
    cand = Candidate(1, "https://x.gov/a", "decree", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "type": "Legal/Regulatory Monitor", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=("legal", "regulatory"),
    )
    assert decisions[0].keep is True


def test_prefilter_gazette_keyword_whole_word_negative() -> None:
    """'paralegal' does not match the whole word 'legal'.
    N1: Tier 1 undated is kept regardless of source type, so exercise the
    whole-word rule at Tier 2, where the gazette-type gate still applies."""
    cand = Candidate(1, "https://x.gov/a", "decree", None, "rss")
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "2", "type": "Paralegal Services", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=("legal",),
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == REASON_UNDATED_NOT_GAZETTE


def test_prefilter_inbox_bypasses_age_and_headline() -> None:
    old_no_words = Candidate(
        None, "https://x.gov/a", "sports team wins", "2020-01-01", "inbox",
    )
    decisions = prefilter(
        [old_no_words],
        existing_canonical_urls=set(),
        sources_by_id={},
        policy_words=set(),
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is True


def test_prefilter_non_latin_substring_match() -> None:
    cand = Candidate(
        1, "https://x.gov/a", "พระราชบัญญัติใหม่", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"tier": "3", "flags": ""}},
        policy_words={"พระราชบัญญัติ"},
        lookback_days=14,
        today=date(2026, 11, 16),
    )
    assert decisions[0].keep is True


def test_prefilter_decision_invariants() -> None:
    with pytest.raises(ValueError):
        PrefilterDecision(
            candidate=Candidate(1, "https://x.gov/a", "t", None, "rss"),
            keep=True, reason="oops",
        )
    with pytest.raises(ValueError):
        PrefilterDecision(
            candidate=Candidate(1, "https://x.gov/a", "t", None, "rss"),
            keep=False, reason="",
        )


def test_prefilter_url_pattern_skip() -> None:
    cand = Candidate(
        1, "https://x.gov/kalender/Default.aspx", "decree", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"tier": "1", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        url_skip_patterns=("kurs", "kalender", "ctas", "informasi-kurs"),
    )
    assert decisions[0].keep is False
    assert decisions[0].reason == REASON_URL_PATTERN_SKIP


def test_prefilter_url_pattern_kursus_not_skipped() -> None:
    """'kurs' must not match the whole path segment 'kursus'."""
    cand = Candidate(
        1, "https://x.gov/kursus/page", "decree", "2026-11-10", "rss",
    )
    decisions = prefilter(
        [cand],
        existing_canonical_urls=set(),
        sources_by_id={1: {"tier": "1", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        url_skip_patterns=("kurs",),
    )
    assert decisions[0].keep is True


def test_prefilter_over_source_cap_keeps_dated_first() -> None:
    """5 candidates from one gazette source: 2 dated + 3 undated. Cap=3.
    Kept: newest dated (b), then older dated (a), then lowest-URL undated (c).
    Dropped: d, e (over_source_cap)."""
    candidates = [
        Candidate(1, "https://x.gov/a", "decree", "2026-11-10", "rss"),
        Candidate(1, "https://x.gov/b", "decree", "2026-11-15", "rss"),
        Candidate(1, "https://x.gov/c", "decree", None, "rss"),
        Candidate(1, "https://x.gov/d", "decree", None, "rss"),
        Candidate(1, "https://x.gov/e", "decree", None, "rss"),
    ]
    decisions = prefilter(
        candidates,
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "type": "Official Gazette", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        gazette_type_keywords=("gazette",),
        per_source_cap=3,
    )
    kept_urls = {d.candidate.url for d in decisions if d.keep}
    assert kept_urls == {
        "https://x.gov/a", "https://x.gov/b", "https://x.gov/c",
    }
    dropped = [d for d in decisions if not d.keep]
    assert len(dropped) == 2
    assert all(d.reason == REASON_OVER_SOURCE_CAP for d in dropped)


def test_count_reasons_reports_per_reason() -> None:
    candidates = [
        Candidate(1, "https://x.gov/kalender/x", "decree", "2026-11-10", "rss"),
        Candidate(1, "https://x.gov/kurs/y", "decree", "2026-11-10", "rss"),
    ]
    decisions = prefilter(
        candidates,
        existing_canonical_urls=set(),
        sources_by_id={1: {"tier": "1", "flags": ""}},
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 16),
        url_skip_patterns=("kalender", "kurs"),
    )
    counts = count_reasons(decisions)
    assert counts.get(REASON_URL_PATTERN_SKIP) == 2


# ===========================================================================
# scout/pipeline.py -- untrustworthy-date helper
# ===========================================================================

def test_detect_untrustworthy_date_sources_flood() -> None:
    """25 candidates from one source, all the same date, meets defaults."""
    from scout.pipeline import _detect_untrustworthy_date_sources
    candidates = [
        Candidate(1, f"https://x.gov/{i}", "t", "2026-11-17", "rss")
        for i in range(25)
    ]
    config = {
        "untrustworthy_date": {"min_candidates": 20, "same_date_pct": 90},
    }
    result = _detect_untrustworthy_date_sources(candidates, config)
    assert result == {1: 25}


def test_detect_untrustworthy_date_sources_below_min() -> None:
    from scout.pipeline import _detect_untrustworthy_date_sources
    candidates = [
        Candidate(1, f"https://x.gov/{i}", "t", "2026-11-17", "rss")
        for i in range(10)
    ]
    config = {
        "untrustworthy_date": {"min_candidates": 20, "same_date_pct": 90},
    }
    result = _detect_untrustworthy_date_sources(candidates, config)
    assert result == {}


def test_detect_untrustworthy_date_sources_dates_vary() -> None:
    """25 candidates but dates differ widely; not flagged."""
    from scout.pipeline import _detect_untrustworthy_date_sources
    candidates = [
        Candidate(
            1, f"https://x.gov/{i}", "t",
            f"2026-11-{10 + (i % 5):02d}", "rss",
        )
        for i in range(25)
    ]
    config = {
        "untrustworthy_date": {"min_candidates": 20, "same_date_pct": 90},
    }
    result = _detect_untrustworthy_date_sources(candidates, config)
    assert result == {}


def test_prefilter_same_date_flood_treated_as_undated() -> None:
    """25 same-dated candidates from one source are detected as a flood.
    N1: the flood nulls the date for GATING only. Because the source is
    Tier 1, the candidates are now KEPT, and the original date is preserved
    on the stored candidate (not overwritten with 'unknown')."""
    from scout.pipeline import _detect_untrustworthy_date_sources
    candidates = [
        Candidate(1, f"https://x.gov/{i}", "decree", "2026-11-17", "rss")
        for i in range(25)
    ]
    config = {
        "untrustworthy_date": {"min_candidates": 20, "same_date_pct": 90},
    }
    flood = _detect_untrustworthy_date_sources(candidates, config)
    assert 1 in flood

    decisions = prefilter(
        candidates,
        existing_canonical_urls=set(),
        sources_by_id={
            1: {"tier": "1", "type": "Government Ministry", "flags": ""},
        },
        policy_words={"decree"},
        lookback_days=14,
        today=date(2026, 11, 17),
        untrustworthy_sources=set(flood.keys()),
        gazette_type_keywords=(
            "gazette", "legislative", "legislation", "legal", "regulatory",
        ),
    )
    # N1: Tier 1 + flood-nulled date = kept, original date preserved.
    assert all(d.keep for d in decisions)
    assert all(d.candidate.published_at == "2026-11-17" for d in decisions)
    # And the 25 fit comfortably under the per-source undated cap (40).
    assert len(decisions) == 25


# ===========================================================================
# scout/pipeline.py
# ===========================================================================

def test_pipeline_creates_run_with_zero_sources(
    tmp_path: Path, fake_http
) -> None:
    with Database(tmp_path / "codex.db") as db:
        summary = pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
    assert summary.run_id > 0
    assert summary.totals["found"] == 0
    assert summary.totals["fetched"] == 0
    assert summary.errors == []


def test_pipeline_skips_unsupported_method(
    tmp_path: Path, fake_http
) -> None:
    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "Manual source", "url": "https://example.gov.bn/",
            "method": None, "flags": "",
        })
        summary = pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
    assert summary.counts["sources_skipped"] == 1
    assert summary.counts["sources_processed"] == 0


def test_pipeline_skips_australia(tmp_path: Path, fake_http) -> None:
    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "AU", "url": "https://treasury.gov.au/",
            "method": "rss", "feed_url": "https://treasury.gov.au/feed.xml",
            "country": "Australia", "flags": "",
        })
        summary = pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
    assert summary.counts["sources_skipped"] == 1


def test_pipeline_runs_rss_source_and_persists_candidates(
    tmp_path: Path, fake_http
) -> None:
    feed_url = "https://example.gov.bn/feed.xml"
    page_a = "https://example.gov.bn/a"
    page_b = "https://example.gov.bn/b"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )
    fake_http[page_a] = _html("Policy A page", url=page_a)
    fake_http[page_b] = _html("Policy B page", url=page_b)

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "RSS Source", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary = pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
        counts = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]
        fetched = db.query(
            "SELECT COUNT(*) AS n FROM candidates WHERE stage='fetched'"
        )[0]["n"]
        runs = db.query("SELECT * FROM runs ORDER BY run_id DESC LIMIT 1")[0]

    assert counts == 2
    assert fetched == 2
    assert summary.totals["fetched"] == 2
    assert json.loads(runs["counts_json"])["totals"]["fetched"] == 2


def test_pipeline_persists_filtered_candidates(
    tmp_path: Path, fake_http
) -> None:
    # Feed item title has no policy words; source is Tier 3 gazette.
    feed_url = "https://example.gov.bn/feed.xml"
    feed_xml = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>x</title>
<item><title>Sports team wins</title><link>https://example.gov.bn/nope</link></item>
</channel></rss>"""
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(200, content=feed_xml, url=feed_url)

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "Tier 3 Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "3", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary = pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
        filtered = db.query(
            "SELECT * FROM candidates WHERE stage='filtered'"
        )

    assert len(filtered) == 1
    assert filtered[0]["failure_reason"] == REASON_NO_POLICY_WORDS
    assert summary.totals["filtered"] == 1
    assert summary.totals["fetched"] == 0


def test_pipeline_drains_inbox(
    tmp_path: Path, fake_http
) -> None:
    inbox = tmp_path / "inbox.txt"
    inbox.write_text("https://example.gov.bn/inbox-item\n", encoding="utf-8")
    page_url = "https://example.gov.bn/inbox-item"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[page_url] = _html("Inbox content", url=page_url)

    with Database(tmp_path / "codex.db") as db:
        summary = pipeline_mod.run_scout(
            database=db, inbox_path=inbox, today=date(2026, 11, 16),
        )
        candidates = db.query(
            "SELECT * FROM candidates WHERE discovered_via='inbox'"
        )

    assert len(candidates) == 1
    assert candidates[0]["stage"] == "fetched"
    assert summary.totals["fetched"] == 1


def test_pipeline_budget_exhausted_during_discovery_keeps_candidates(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    """Budget exhausted during discovery: kept candidates must be saved as
    stage='new' and none may be lost."""
    feed_url = "https://example.gov.bn/feed.xml"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )

    import scout.pipeline as pipeline_mod_local
    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 1, "lookback_days": 14},
    )

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "RSS Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        rows = db.query("SELECT stage, url FROM candidates ORDER BY url")

    assert len(rows) == 2
    assert {r["url"] for r in rows} == {
        "https://example.gov.bn/a", "https://example.gov.bn/b",
    }
    assert all(r["stage"] == "new" for r in rows)
    assert summary.budget_exhausted_during == "discovery"
    assert summary.totals["new"] == 2
    assert summary.totals["fetched"] == 0


def test_pipeline_budget_exhausted_mid_fetch_leaves_remaining_new(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    feed_url = "https://example.gov.bn/feed.xml"
    page_a = "https://example.gov.bn/a"
    page_b = "https://example.gov.bn/b"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )
    fake_http[page_a] = _html("Policy A page", url=page_a)
    fake_http[page_b] = _html("Policy B page", url=page_b)

    import scout.pipeline as pipeline_mod_local
    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 2, "lookback_days": 14},
    )

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "RSS Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        rows = db.query("SELECT stage, url FROM candidates ORDER BY url")

    assert len(rows) == 2
    assert all(r["stage"] == "new" for r in rows)
    assert summary.budget_exhausted_during == "fetch"
    assert summary.totals["new"] == 2
    assert summary.totals["fetched"] == 0


def test_pipeline_next_run_drains_new_without_duplicates(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    feed_url = "https://example.gov.bn/feed.xml"
    page_a = "https://example.gov.bn/a"
    page_b = "https://example.gov.bn/b"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )
    fake_http[page_a] = _html("Policy A page", url=page_a)
    fake_http[page_b] = _html("Policy B page", url=page_b)

    import scout.pipeline as pipeline_mod_local

    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 1, "lookback_days": 14},
    )
    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "RSS Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary1 = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        after_run1 = db.query(
            "SELECT candidate_id, stage, url FROM candidates ORDER BY url"
        )
        assert summary1.budget_exhausted_during == "discovery"
        assert len(after_run1) == 2
        assert all(r["stage"] == "new" for r in after_run1)
        original_ids_by_url = {r["url"]: r["candidate_id"] for r in after_run1}

        monkeypatch.setattr(
            pipeline_mod_local,
            "get_settings",
            lambda: {"max_requests_per_run": 100, "lookback_days": 14},
        )
        summary2 = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 17),
        )
        after_run2 = db.query(
            "SELECT candidate_id, stage, url, failure_reason "
            "FROM candidates ORDER BY url, candidate_id"
        )

    fetched_rows = [r for r in after_run2 if r["stage"] == "fetched"]
    assert len(fetched_rows) == 2
    for r in fetched_rows:
        assert original_ids_by_url[r["url"]] == r["candidate_id"]

    assert len(after_run2) == 2

    filtered_rows = [r for r in after_run2 if r["stage"] == "filtered"]
    assert filtered_rows == []

    assert summary2.budget_exhausted_during is None
    assert summary2.totals["fetched"] == 2
    assert summary2.totals["new"] == 0
    assert summary2.totals["filtered"] == 0
    assert summary2.totals["duplicates"] == 2


def test_pipeline_two_runs_same_feed_row_count_stable_filtered_case(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    feed_url = "https://example.gov.bn/feed.xml"
    feed_xml = b"""<?xml version="1.0"?>
<rss version="2.0"><channel><title>x</title>
<item><title>Sports team wins</title><link>https://example.gov.bn/sport</link></item>
</channel></rss>"""
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(200, content=feed_xml, url=feed_url)

    import scout.pipeline as pipeline_mod_local
    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 100, "lookback_days": 14},
    )

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "Tier 3 Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "3", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        pipeline_mod.run_scout(database=db, today=date(2026, 11, 16))
        count1 = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]
        filtered1 = db.query(
            "SELECT COUNT(*) AS n FROM candidates WHERE stage='filtered'"
        )[0]["n"]

        summary2 = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 17),
        )
        count2 = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]

    assert count1 == 1
    assert filtered1 == 1
    assert count2 == count1
    assert summary2.totals["duplicates"] == 1
    assert summary2.totals["filtered"] == 0
    assert summary2.totals["new"] == 0


def test_pipeline_two_runs_same_feed_row_count_stable_kept_case(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    feed_url = "https://example.gov.bn/feed.xml"
    page_a = "https://example.gov.bn/a"
    page_b = "https://example.gov.bn/b"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )
    fake_http[page_a] = _html("Policy A page", url=page_a)
    fake_http[page_b] = _html("Policy B page", url=page_b)

    import scout.pipeline as pipeline_mod_local

    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 1, "lookback_days": 14},
    )
    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "RSS Gazette", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary1 = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        count1 = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]
        new1 = db.query(
            "SELECT COUNT(*) AS n FROM candidates WHERE stage='new'"
        )[0]["n"]
        assert summary1.budget_exhausted_during == "discovery"
        assert count1 == 2
        assert new1 == 2

        monkeypatch.setattr(
            pipeline_mod_local,
            "get_settings",
            lambda: {"max_requests_per_run": 3, "lookback_days": 14},
        )
        summary2 = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 17),
        )
        count2 = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]
        stages = [
            r["stage"]
            for r in db.query("SELECT stage FROM candidates ORDER BY url")
        ]

    assert count2 == count1 == 2
    assert stages == ["fetched", "fetched"]
    assert summary2.totals["duplicates"] == 2
    assert summary2.totals["filtered"] == 0
    assert summary2.totals["new"] == 0
    assert summary2.totals["fetched"] == 2


def test_pipeline_reports_undated_drop_reason(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    """Non-gazette Tier 2 source with 2 undated RSS items -> both dropped
    as undated_not_gazette and counted in the report, nothing persisted.
    (N1 keeps undated Tier 1, so this test now runs at Tier 2.)"""
    feed_url = "https://example.gov.bn/feed.xml"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[feed_url] = FakeResponse(
        200, content=RSS_XML, url=feed_url,
        headers={"Content-Type": "application/rss+xml"},
    )

    import scout.pipeline as pipeline_mod_local
    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {"max_requests_per_run": 100, "lookback_days": 14},
    )

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "GovMinistry", "url": "https://example.gov.bn/",
            "method": "rss", "feed_url": feed_url,
            "tier": "2", "country": "Brunei",
            "type": "Government Ministry", "flags": "",
        })
        summary = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        rows = db.query("SELECT stage FROM candidates")

    assert summary.totals["undated_not_gazette"] == 2
    assert summary.totals["kept_undated"] == 0
    assert len(rows) == 0


def test_pipeline_over_source_cap_not_persisted_and_capped(
    tmp_path: Path, fake_http, monkeypatch
) -> None:
    """60 undated sitemap URLs, gazette source, cap=50: 50 kept, 10 dropped
    with over_source_cap, only 50 rows persisted (the extras not stored)."""
    urls_xml = "".join(
        f"<url><loc>https://example.gov.bn/p{i:02d}</loc></url>"
        for i in range(60)
    )
    sitemap_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{urls_xml}"
        "</urlset>"
    ).encode()
    sitemap_url = "https://example.gov.bn/sitemap.xml"
    fake_http[_robots_none().url] = _robots_none()
    fake_http[sitemap_url] = FakeResponse(
        200, content=sitemap_xml, url=sitemap_url,
        headers={"Content-Type": "application/xml"},
    )
    for i in range(60):
        fake_http[f"https://example.gov.bn/p{i:02d}"] = _html(
            f"Policy {i}", url=f"https://example.gov.bn/p{i:02d}",
        )

    import scout.pipeline as pipeline_mod_local
    # N1: raise the undated Tier 1 cap so this test still exercises
    # per_source_cap (gate 11) in isolation. With the default 40, the N1
    # cap would fire first and gate 11 would never decide.
    monkeypatch.setattr(
        pipeline_mod_local,
        "get_settings",
        lambda: {
            "max_requests_per_run": 500,
            "lookback_days": 14,
            "undated_tier1_cap_per_source": 100,
        },
    )

    with Database(tmp_path / "codex.db") as db:
        db.insert("sources", {
            "name": "Gazette Sitemap", "url": "https://example.gov.bn/",
            "method": "sitemap", "sitemap_url": sitemap_url,
            "tier": "1", "country": "Brunei",
            "type": "Official Gazette", "flags": "",
        })
        summary = pipeline_mod.run_scout(
            database=db, today=date(2026, 11, 16),
        )
        count = db.query("SELECT COUNT(*) AS n FROM candidates")[0]["n"]
        stages = db.query("SELECT DISTINCT stage FROM candidates")

    assert summary.totals["over_source_cap"] == 10
    assert count == 50
    assert {r["stage"] for r in stages} == {"fetched"}


# ===========================================================================
# tools/run_scout.py
# ===========================================================================

def test_run_scout_cli_returns_zero(monkeypatch, tmp_path: Path) -> None:
    fake_summary = pipeline_mod.RunSummary(
        run_id=42,
        started_at="2026-11-16T00:00:00Z",
        finished_at="2026-11-16T00:00:01Z",
        counts={"totals": {}, "inbox": {}, "per_source": {}},
        errors=[],
        learning_mode=True,
        budget_max=500,
        budget_used=3,
        budget_exhausted_during=None,
    )
    monkeypatch.setattr(
        pipeline_mod, "run_scout", lambda **kw: fake_summary
    )
    import tools.run_scout as cli
    monkeypatch.setattr(cli, "LAST_RUN_PATH", tmp_path / "last_run.json")

    rc = cli.main([])
    assert rc == 0
    assert (tmp_path / "last_run.json").exists()


def test_run_scout_cli_json_output(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    fake_summary = pipeline_mod.RunSummary(
        run_id=7,
        started_at="x",
        finished_at="y",
        counts={"totals": {"found": 1}, "inbox": {}, "per_source": {}},
        errors=[],
        learning_mode=True,
        budget_max=500,
        budget_used=1,
        budget_exhausted_during=None,
    )
    monkeypatch.setattr(
        pipeline_mod, "run_scout", lambda **kw: fake_summary
    )
    import tools.run_scout as cli
    monkeypatch.setattr(cli, "LAST_RUN_PATH", tmp_path / "last_run.json")

    rc = cli.main(["--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["run_id"] == 7
    assert payload["counts"]["totals"]["found"] == 1


def test_run_scout_cli_returns_one_on_errors(
    monkeypatch, tmp_path: Path
) -> None:
    fake_summary = pipeline_mod.RunSummary(
        run_id=8,
        started_at="x",
        finished_at="y",
        counts={"totals": {}, "inbox": {}, "per_source": {}},
        errors=["some failure"],
        learning_mode=True,
        budget_max=500,
        budget_used=1,
        budget_exhausted_during=None,
    )
    monkeypatch.setattr(
        pipeline_mod, "run_scout", lambda **kw: fake_summary
    )
    import tools.run_scout as cli
    monkeypatch.setattr(cli, "LAST_RUN_PATH", tmp_path / "last_run.json")

    rc = cli.main([])
    assert rc == 1