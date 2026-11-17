"""Tests for scout.fetch. No network — sessions and time are faked.

Uses pytest's built-in `monkeypatch` fixture (no pytest-mock, no freezegun).
"""
from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from scout import fetch as fetch_mod
from scout.fetch import (
    Document,
    FetchConfig,
    HostRateLimiter,
    _is_ssl_error,
    _parse_retry_after,
    _should_retry_status,
    detect_language,
    fetch,
)


# ---------------------------------------------------------------------------
# Sample texts
#
# Latin samples are short primitives repeated three times. Non-Latin script
# samples are built from a small primitive (encoded as \uXXXX so copy/paste
# is UTF-8-safe) multiplied by 10. All samples are > 50 characters after
# stripping, and their script identity is verified by
# test_sample_constants_are_well_formed.
# ---------------------------------------------------------------------------

_EN_SAMPLE = "The government has announced a new policy for the country today. "
LONG_EN = (_EN_SAMPLE * 3).strip()

# Includes the Malay-distinctive marker "baharu".
_MS_SAMPLE = (
    "Kerajaan Brunei telah mengumumkan dasar baharu untuk pembangunan negara. "
)
LONG_MS = (_MS_SAMPLE * 3).strip()

# Includes the Indonesian-distinctive marker "kebijakan".
_ID_SAMPLE = (
    "Pemerintah Indonesia telah mengumumkan kebijakan baru untuk pembangunan "
    "ekonomi nasional. "
)
LONG_ID = (_ID_SAMPLE * 3).strip()

_VI_SAMPLE = (
    "Chính phủ Việt Nam đã công bố chính sách mới về phát triển kinh tế quốc gia. "
)
LONG_VI = (_VI_SAMPLE * 3).strip()

# Thai: สวัสดี (hello) = U+0E2A U+0E27 U+0E31 U+0E2A U+0E14 U+0E35 — all in the
# Thai block U+0E00..U+0E7F.
_TH_WORD = "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"
LONG_TH = ((_TH_WORD + " ") * 10).strip()

# Khmer: សួស្តី (hello) — all in Khmer block U+1780..U+17FF.
_KM_WORD = "\u179f\u17bd\u179f\u17d2\u178f\u17b8"
LONG_KM = ((_KM_WORD + " ") * 10).strip()

# Lao: ສະບາຍດີ (hello) = U+0EAA U+0EB0 U+0E9A U+0EB2 U+0E8D U+0E94 U+0EB5.
# All in Lao block U+0E80..U+0EFF. Do NOT use \u0E30 (SARA A, which is Thai).
_LO_WORD = "\u0eaa\u0eb0\u0e9a\u0eb2\u0e8d\u0e94\u0eb5"
LONG_LO = ((_LO_WORD + " ") * 10).strip()

# Burmese: မင်္ဂလာပါ (hello) — all in Myanmar block U+1000..U+109F.
_MY_WORD = "\u1019\u1004\u103a\u1039\u1002\u101c\u102c\u1015\u102b"
LONG_MY = ((_MY_WORD + " ") * 10).strip()

# Tetum contains several of the language's distinctive marker words
# ("sira", "ne'e", "husi", "obrigadu") so the marker-based detector fires.
_TET_SAMPLE = (
    "Governu Timor-Leste anunsia ona katak sira sei implementa polítika foun "
    "ne'e husi ministériu hotu-hotu. Tetum sai língua ofisiál no obrigadu atu "
    "uza iha dokumentu ofisiál. "
)
LONG_TET = (_TET_SAMPLE * 2).strip()


def test_sample_constants_are_well_formed() -> None:
    """Fail loudly if a paste has truncated any sample constant."""
    samples = [
        ("LONG_EN", LONG_EN, None),
        ("LONG_MS", LONG_MS, None),
        ("LONG_ID", LONG_ID, None),
        ("LONG_VI", LONG_VI, None),
        ("LONG_TH", LONG_TH, 0x0E00),
        ("LONG_KM", LONG_KM, 0x1780),
        ("LONG_LO", LONG_LO, 0x0E80),
        ("LONG_MY", LONG_MY, 0x1000),
        ("LONG_TET", LONG_TET, None),
    ]
    for name, text, block_start in samples:
        stripped = text.strip()
        assert len(stripped) >= 50, (
            f"{name} is only {len(stripped)} characters after stripping; "
            f"samples must be at least 50 to exercise the detectors. "
            f"The paste was likely mangled."
        )
        if block_start is not None:
            block_end = block_start + 0x7F
            has_script_char = any(
                block_start <= ord(c) <= block_end for c in stripped
            )
            assert has_script_char, (
                f"{name} contains no characters in Unicode block "
                f"U+{block_start:04X}..U+{block_end:04X}. The paste was "
                f"likely mangled and lost the non-Latin characters."
            )
        # For script samples, make sure NO characters from the neighbouring
        # Thai block leaked in. This is what broke _LO_WORD in the previous
        # draft (SARA A is U+0E30, which is Thai, not Lao).
        if block_start == 0x0E80:  # Lao
            thai_chars = [c for c in stripped if 0x0E00 <= ord(c) <= 0x0E7F]
            assert not thai_chars, (
                f"{name} contains Thai characters "
                f"{[hex(ord(c)) for c in thai_chars]}; a pure-Lao sample "
                f"must use only Lao code points."
            )


# ---------------------------------------------------------------------------
# Fakes: response, session, PDF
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
    """Session-like object that returns pre-scripted responses per URL."""

    def __init__(self, responses: dict) -> None:
        self.responses = responses
        self.calls: list[str] = []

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


class FakePdfPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_clock(monkeypatch):
    """Advanceable monotonic clock. Each sleep() also advances the clock."""
    state = {"now": 0.0, "sleeps": []}

    def fake_monotonic() -> float:
        return state["now"]

    def fake_sleep(seconds: float) -> None:
        state["sleeps"].append(float(seconds))
        state["now"] += float(seconds)

    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    monkeypatch.setattr(time, "sleep", fake_sleep)
    return state


@pytest.fixture(autouse=True)
def mock_save_text(monkeypatch):
    """Never touch data/texts/ during tests."""
    monkeypatch.setattr(
        "scout.fetch._save_text",
        lambda cid, text: f"data/texts/{cid or 'tmp'}.txt",
    )


@pytest.fixture
def zero_rate_limiter() -> HostRateLimiter:
    return HostRateLimiter(min_interval=0.0)


@pytest.fixture
def fetch_log_capture(monkeypatch):
    """Capture every message passed to scout.fetch.log.info().

    Intercepts log.info directly rather than going through logging handlers.
    This bypasses pytest's logging plugin, the logger's effective level, and
    any lingering logging.disable() state — all of which can vary across
    pytest versions and plugins. We are testing *what scout.fetch tries to
    log*, not how pytest routes it.

    Returns a list of formatted message strings in call order.
    """
    # Reset any global disable() state left by other test modules or plugins.
    logging.disable(logging.NOTSET)

    captured: list[str] = []

    def fake_info(msg, *args, **kwargs):
        try:
            formatted = (msg % args) if args else msg
        except Exception:
            formatted = str(msg)
        captured.append(formatted)

    monkeypatch.setattr(fetch_mod.log, "info", fake_info)
    return captured


def _fetch_lines(lines: list[str], prefix: str) -> list[str]:
    return [m for m in lines if m.startswith(prefix)]


def _html_ok(url: str = "https://example.gov.bn/") -> FakeResponse:
    return FakeResponse(
        200,
        text="<html><body><article><p>Hi</p></article></body></html>",
        url=url,
        headers={"Content-Type": "text/html; charset=utf-8"},
    )


def _pdf_ok(url: str = "https://example.gov.bn/report.pdf") -> FakeResponse:
    return FakeResponse(
        200,
        url=url,
        content=b"%PDF-1.4 fake pdf bytes",
        headers={"Content-Type": "application/pdf"},
    )


def _robots_ok(host: str = "example.gov.bn") -> FakeResponse:
    return FakeResponse(404, text="", url=f"https://{host}/robots.txt")


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [200, 201, 204, 301, 400, 401, 403, 404, 418])
def test_should_retry_status_false_for_non_retryables(status: int) -> None:
    assert _should_retry_status(status) is False


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 599])
def test_should_retry_status_true_for_retryables(status: int) -> None:
    assert _should_retry_status(status) is True


def test_parse_retry_after_delta_seconds() -> None:
    assert _parse_retry_after({"Retry-After": "7"}) == 7.0
    assert _parse_retry_after({"Retry-After": "0"}) == 0.0
    assert _parse_retry_after({"Retry-After": "3.5"}) == 3.5


def test_parse_retry_after_http_date_in_past_returns_zero() -> None:
    assert _parse_retry_after({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}) == 0.0


def test_parse_retry_after_http_date_in_future_is_positive() -> None:
    future = datetime.now(timezone.utc) + timedelta(hours=1)
    header = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
    delay = _parse_retry_after({"Retry-After": header})
    assert delay is not None
    assert 3500 < delay < 3700


def test_parse_retry_after_missing_or_invalid() -> None:
    assert _parse_retry_after({}) is None
    assert _parse_retry_after({"Retry-After": ""}) is None
    assert _parse_retry_after({"Retry-After": "garbage"}) is None


def test_is_ssl_error_true_cases() -> None:
    assert _is_ssl_error(requests.exceptions.SSLError("bad cert")) is True
    assert _is_ssl_error(requests.exceptions.ConnectionError("certificate error")) is True
    assert _is_ssl_error(requests.exceptions.ConnectionError("SSL handshake failed")) is True


def test_is_ssl_error_false_case() -> None:
    assert _is_ssl_error(requests.exceptions.ConnectionError("reset by peer")) is False
    assert _is_ssl_error(ValueError("nope")) is False


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

def test_detect_language_thai() -> None:
    assert detect_language(LONG_TH) == "th"


def test_detect_language_khmer() -> None:
    assert detect_language(LONG_KM) == "km"


def test_detect_language_lao() -> None:
    assert detect_language(LONG_LO) == "lo"


def test_detect_language_myanmar() -> None:
    assert detect_language(LONG_MY) == "my"


def test_detect_language_vietnamese() -> None:
    assert detect_language(LONG_VI) == "vi"


def test_detect_language_malay() -> None:
    assert detect_language(LONG_MS) == "ms"


def test_detect_language_indonesian() -> None:
    assert detect_language(LONG_ID) == "id"


def test_detect_language_english() -> None:
    assert detect_language(LONG_EN) == "en"


def test_detect_language_tetum() -> None:
    assert detect_language(LONG_TET) == "tet"


def test_detect_language_short_text_returns_none() -> None:
    """Latin <50 chars -> None; short script text still detected (by design)."""
    assert detect_language("Hello world.") is None
    assert detect_language("Ini adalah teks pendek.") is None
    assert detect_language("a" * 49) is None
    # Script detection runs before the length gate.
    assert detect_language(_TH_WORD) == "th"
    assert detect_language(_KM_WORD) == "km"
    assert detect_language(_LO_WORD) == "lo"
    assert detect_language(_MY_WORD) == "my"


def test_detect_language_50_chars_latin_passes() -> None:
    text = "The government has announced a policy for the country today."
    assert len(text) >= 50
    assert detect_language(text) == "en"


def test_detect_language_none_on_empty() -> None:
    assert detect_language("") is None
    assert detect_language("   \n\t  ") is None
    assert detect_language(None) is None


def test_detect_language_sample_capped_at_5000() -> None:
    """A huge Malay text with English appended stays Malay (sample cap)."""
    text = LONG_MS * 100 + " english english english " * 200
    assert detect_language(text) == "ms"


# ---------------------------------------------------------------------------
# FetchConfig.from_settings
# ---------------------------------------------------------------------------

def test_fetch_config_from_settings_defaults(monkeypatch) -> None:
    for key in (
        "FETCH_CONNECT_TIMEOUT",
        "FETCH_READ_TIMEOUT",
        "FETCH_MAX_RETRIES",
        "FETCH_MAX_SECONDS_PER_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = FetchConfig.from_settings(settings={})
    assert cfg.connect_timeout == 10.0
    assert cfg.read_timeout == 30.0
    assert cfg.max_retries == 3
    assert cfg.max_seconds_per_url == 120.0
    assert cfg.backoff_seconds == (2.0, 5.0, 10.0)


def test_fetch_config_from_settings_overrides() -> None:
    cfg = FetchConfig.from_settings(settings={
        "fetch_connect_timeout": 5,
        "fetch_read_timeout": 20,
        "fetch_max_retries": 1,
        "fetch_max_seconds_per_url": 45,
    })
    assert cfg.connect_timeout == 5.0
    assert cfg.read_timeout == 20.0
    assert cfg.max_retries == 1
    assert cfg.max_seconds_per_url == 45.0


# ---------------------------------------------------------------------------
# Document -> candidate update
# ---------------------------------------------------------------------------

def test_document_to_candidate_update() -> None:
    doc = Document(
        candidate_id=42,
        url="https://example.gov.bn/",
        status="fetched",
        text="abc",
        text_path="data/texts/42.txt",
        content_hash="deadbeef",
        language="en",
        extractor="trafilatura",
    )
    update = doc.to_candidate_update(fetched_at="2026-11-16T00:00:00Z")
    assert update["fetched_at"] == "2026-11-16T00:00:00Z"
    assert update["stage"] == "fetched"
    assert update["text_path"] == "data/texts/42.txt"
    assert update["content_hash"] == "deadbeef"
    assert update["language"] == "en"
    assert update["failure_reason"] is None


# ---------------------------------------------------------------------------
# Fetch: robots
# ---------------------------------------------------------------------------

def test_robots_disallow_blocks_fetch(fake_clock, zero_rate_limiter) -> None:
    url = "https://example.gov.bn/secret"
    robots_text = "User-agent: *\nDisallow: /\n"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": FakeResponse(200, robots_text),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.error_class == "robots_disallowed"
    assert session.calls == ["https://example.gov.bn/robots.txt"]
    assert fake_clock["sleeps"] == []


def test_robots_404_does_not_block(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: _html_ok(url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"


# ---------------------------------------------------------------------------
# Fetch: retries
# ---------------------------------------------------------------------------

def test_retry_on_timeout_then_succeed(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: [requests.Timeout("timed out"), _html_ok(url)],
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert doc.text == LONG_EN
    assert fake_clock["sleeps"] == [2.0]
    assert session.calls.count(url) == 2


def test_retry_on_503_then_succeed(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: [FakeResponse(503, text="busy", url=url), _html_ok(url)],
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert fake_clock["sleeps"] == [2.0]


def test_no_retry_on_404(fake_clock, zero_rate_limiter) -> None:
    url = "https://example.gov.bn/missing"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(404, text="Not Found", url=url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.http_status == 404
    assert doc.error_class == "http_error"
    assert session.calls.count(url) == 1
    assert fake_clock["sleeps"] == []


def test_no_retry_on_403(fake_clock, zero_rate_limiter) -> None:
    url = "https://example.gov.bn/forbidden"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(403, text="Forbidden", url=url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.http_status == 403
    assert doc.error_class == "http_error"
    assert session.calls.count(url) == 1
    assert fake_clock["sleeps"] == []


def test_no_retry_on_ssl_error(fake_clock, zero_rate_limiter) -> None:
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: requests.exceptions.SSLError("certificate verify failed"),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.error_class == "ssl_error"
    assert session.calls.count(url) == 1
    assert fake_clock["sleeps"] == []


def test_retry_after_header_is_honoured(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: [
            FakeResponse(429, text="slow down", url=url,
                         headers={"Retry-After": "7"}),
            _html_ok(url),
        ],
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert fake_clock["sleeps"] == [7.0]


def test_total_time_cap_stops_retrying(fake_clock, zero_rate_limiter) -> None:
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: [
            requests.Timeout("t1"),
            requests.Timeout("t2"),
            requests.Timeout("t3"),
            requests.Timeout("t4"),
        ],
    })
    cfg = FetchConfig(
        max_retries=3,
        max_seconds_per_url=5.0,
        backoff_seconds=(2.0, 5.0, 10.0),
    )
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.error_class == "time_cap_exceeded"
    assert session.calls.count(url) == 2
    assert fake_clock["sleeps"] == [2.0]


# ---------------------------------------------------------------------------
# Fetch: content types
# ---------------------------------------------------------------------------

def test_html_success_populates_fields(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: _html_ok(url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert doc.content_type == "html"
    assert doc.text == LONG_EN
    assert doc.content_hash == hashlib.sha256(LONG_EN.encode("utf-8")).hexdigest()
    assert doc.language == "en"
    assert doc.text_path == "data/texts/tmp.txt"
    assert doc.failure_reason is None
    assert doc.extractor == "trafilatura"


def test_html_with_no_extractable_text_fails(
    fake_clock, zero_rate_limiter, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: "")
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(
            200,
            text="<html><body><p>short</p></body></html>",
            url=url,
            headers={"Content-Type": "text/html"},
        ),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.content_type == "html"
    assert doc.error_class == "no_text"


def test_trafilatura_empty_triggers_fallback_success(
    fake_clock, zero_rate_limiter, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: "")
    body_text = (
        "This page body is long enough that the fallback extractor will "
        "return more than fifty characters of plain text."
    )
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(
            200,
            text=(
                "<html><body><nav>menu</nav>"
                f"<main><p>{body_text}</p></main>"
                "<script>var x=1;</script></body></html>"
            ),
            url=url,
            headers={"Content-Type": "text/html"},
        ),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert doc.content_type == "html"
    assert doc.extractor == "fallback"
    assert body_text[:40] in (doc.text or "")
    assert "menu" not in (doc.text or "")
    assert "var x=1" not in (doc.text or "")


def test_trafilatura_short_triggers_fallback_success(
    fake_clock, zero_rate_limiter, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: "tiny")
    body_text = (
        "This is a longer body of text that the BeautifulSoup fallback "
        "will pick up because trafilatura returned too little content."
    )
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(
            200,
            text=f"<html><body><main><p>{body_text}</p></main></body></html>",
            url=url,
            headers={"Content-Type": "text/html"},
        ),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert doc.extractor == "fallback"
    assert body_text[:40] in (doc.text or "")


def test_fallback_also_short_returns_no_text(
    fake_clock, zero_rate_limiter, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: "")
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(
            200,
            text="<html><body><p>short</p></body></html>",
            url=url,
            headers={"Content-Type": "text/html"},
        ),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.error_class == "no_text"
    assert "extractor=" in (doc.failure_reason or "")


def test_pdf_success(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    class Reader:
        def __init__(self, file):
            pass
        @property
        def pages(self):
            return [FakePdfPage("Page one text."), FakePdfPage("Page two text.")]
    monkeypatch.setattr("scout.fetch.PdfReader", Reader)

    url = "https://example.gov.bn/report.pdf"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: _pdf_ok(url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "fetched"
    assert doc.content_type == "pdf"
    assert doc.extractor is None
    assert "Page one text." in (doc.text or "")
    assert "Page two text." in (doc.text or "")
    assert doc.content_hash is not None


def test_scanned_pdf_is_flagged(fake_clock, zero_rate_limiter, monkeypatch) -> None:
    class Reader:
        def __init__(self, file):
            pass
        @property
        def pages(self):
            return [FakePdfPage(""), FakePdfPage("   ")]
    monkeypatch.setattr("scout.fetch.PdfReader", Reader)

    url = "https://example.gov.bn/scanned.pdf"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: _pdf_ok(url),
    })
    cfg = FetchConfig(max_retries=3)
    doc = fetch(url, zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.content_type == "scanned_pdf"
    assert doc.error_class == "scanned_pdf"
    assert "scanned" in (doc.failure_reason or "").lower()


# ---------------------------------------------------------------------------
# Fetch: invalid URL
# ---------------------------------------------------------------------------

def test_invalid_url_returns_failure(zero_rate_limiter) -> None:
    session = FakeSession({})
    cfg = FetchConfig(max_retries=3)
    doc = fetch("", zero_rate_limiter, session=session, config=cfg)
    assert doc.status == "failed"
    assert doc.error_class == "invalid_url"
    assert session.calls == []


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def test_each_fetch_logs_one_line_on_success(
    fake_clock, zero_rate_limiter, fetch_log_capture, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: _html_ok(url),
    })
    cfg = FetchConfig(max_retries=3)
    fetch(url, zero_rate_limiter, session=session, config=cfg)

    fetch_lines = _fetch_lines(fetch_log_capture, "FETCH ")
    assert len(fetch_lines) == 1
    line = fetch_lines[0]
    assert f"url={url}" in line
    assert "status=fetched" in line
    assert "http=200" in line
    assert "ctype=html" in line
    assert "lang=en" in line
    assert "extractor=trafilatura" in line
    assert LONG_EN not in line


def test_each_fetch_logs_one_line_on_failure(
    fake_clock, zero_rate_limiter, fetch_log_capture
) -> None:
    url = "https://example.gov.bn/missing"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: FakeResponse(404, text="Not Found", url=url),
    })
    cfg = FetchConfig(max_retries=3)
    fetch(url, zero_rate_limiter, session=session, config=cfg)

    fetch_lines = _fetch_lines(fetch_log_capture, "FETCH ")
    assert len(fetch_lines) == 1
    assert "status=failed" in fetch_lines[0]
    assert "http=404" in fetch_lines[0]


def test_each_retry_logs_one_line(
    fake_clock, zero_rate_limiter, fetch_log_capture, monkeypatch
) -> None:
    monkeypatch.setattr("scout.fetch.trafilatura.extract", lambda *a, **kw: LONG_EN)
    url = "https://example.gov.bn/"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": _robots_ok(),
        url: [
            requests.Timeout("t1"),
            requests.Timeout("t2"),
            _html_ok(url),
        ],
    })
    cfg = FetchConfig(max_retries=3)
    fetch(url, zero_rate_limiter, session=session, config=cfg)

    retry_lines = _fetch_lines(fetch_log_capture, "RETRY ")
    assert len(retry_lines) == 2
    assert "attempt=1/4" in retry_lines[0]
    assert "wait=2.0s" in retry_lines[0]
    assert "reason=Timeout" in retry_lines[0]
    assert "attempt=2/4" in retry_lines[1]
    assert "wait=5.0s" in retry_lines[1]


def test_robots_block_logs_info(
    fake_clock, zero_rate_limiter, fetch_log_capture
) -> None:
    url = "https://example.gov.bn/secret"
    robots_text = "User-agent: *\nDisallow: /\n"
    session = FakeSession({
        "https://example.gov.bn/robots.txt": FakeResponse(200, robots_text),
    })
    cfg = FetchConfig(max_retries=3)
    fetch(url, zero_rate_limiter, session=session, config=cfg)

    robots_lines = _fetch_lines(fetch_log_capture, "ROBOTS_BLOCKED ")
    assert len(robots_lines) == 1
    assert f"url={url}" in robots_lines[0]