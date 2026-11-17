"""Fetch for Codex Scout.

Downloads a single URL politely and returns a Document-like result that the
pipeline writes to the candidates table.

Politeness rules (brief rule 8 + Part 4 overrides):

- User-Agent "CodexScout/0.1 (SEAPF research; contact: see README)".
- Obey robots.txt. If disallowed, do not fetch; record the reason.
- 10s connect / 30s read timeouts, configurable via .env
  (FETCH_CONNECT_TIMEOUT, FETCH_READ_TIMEOUT).
- Up to 3 retries (FETCH_MAX_RETRIES) with exponential backoff
  (~2s, 5s, 10s). Retry ONLY on timeouts, connection resets, HTTP 429 and
  HTTP 5xx. NEVER retry 404, 403, other 4xx, SSL errors or robots.txt
  blocks. Honour a Retry-After header when present.
- Total wall-clock cap per URL (FETCH_MAX_SECONDS_PER_URL, default 120s),
  including retries.
- Max 1 request per second per host, also during retries.
- No logins, no paywall bypass. A failed URL never crashes a run; the
  failure is recorded in the returned Document.

Fetch modes
-----------
fetch(..., extract_text=True)  [default]
    HTML -> trafilatura with BeautifulSoup fallback; PDF -> pypdf.
    Document.text, .language, .extractor, .text_path and .content_hash
    are populated. This is the mode used by the prefilter and review.

fetch(..., extract_text=False)
    No extraction. Document.raw_content is populated with the raw response
    bytes and .content_hash is the sha256 of those bytes. .text,
    .language, .extractor and .text_path stay None. This is the mode used by
    discovery adapters that need the original feed / sitemap / HTML bytes.

Raw content is populated in both modes when a response body was received,
but text extraction only runs when extract_text is True.

Text extraction (extract_text=True):
- Scanned PDF (no extractable text) -> flagged as scanned_pdf, not OCR'd.

Language detection (extract_text=True, in priority order):
1. Script detection for Thai, Khmer, Lao, Burmese. Runs FIRST, before any
   length gate, because script evidence is valid on any length of text.
2. Tetum marker words (langdetect does not support Tetum). Also before the
   length gate because markers are whole-word matches, not statistical.
3. Length gate: Latin text under MIN_TEXT_CHARS -> None (langdetect needs
   context to be reliable).
4. Malay vs Indonesian disambiguation via distinctive marker words. These
   two languages are mutually intelligible and langdetect confuses them
   constantly; the marker check makes the result deterministic.
5. Everything else -> langdetect (seeded via DetectorFactory.seed = 0).
6. langdetect failures and empty results -> None.

Logging:
- One INFO line per URL: url, status, http code, content type, language,
  elapsed seconds, extractor, failure reason.
- One INFO line per retry: url, attempt number, wait seconds, reason.
- One INFO line for robots.txt blocks.
- Page text is never logged.

Storage: when extract_text is True the text is written to
data/texts/<candidate_id>.txt. The pipeline is expected to write text_path,
content_hash, language, fetched_at, stage and failure_reason into the
candidates table using Document.to_candidate_update().
"""
from __future__ import annotations

import hashlib
import io
import re
import threading
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
import trafilatura
from bs4 import BeautifulSoup
from langdetect import DetectorFactory, LangDetectException, detect
from pypdf import PdfReader
from urllib.robotparser import RobotFileParser

from scout import urlutil
from scout.config import REPO_ROOT, get_settings
from scout.log import get_logger

log = get_logger("fetch")

# Determinism for langdetect. Must run before any detect() call.
DetectorFactory.seed = 0

USER_AGENT = "CodexScout/0.1 (SEAPF research; contact: see README)"
TEXTS_DIR = REPO_ROOT / "data" / "texts"

DEFAULT_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 5.0, 10.0)
DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_READ_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_SECONDS_PER_URL = 120.0

# Language detection bounds.
MIN_TEXT_CHARS = 50
LANG_SAMPLE_CHARS = 5000


# ---------------------------------------------------------------------------
# Config object
# ---------------------------------------------------------------------------

@dataclass
class FetchConfig:
    """Settings for one fetch call.

    Construct with FetchConfig.from_settings() in production, or construct
    directly with explicit values in tests.
    """

    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT
    read_timeout: float = DEFAULT_READ_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    max_seconds_per_url: float = DEFAULT_MAX_SECONDS_PER_URL
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS

    @classmethod
    def from_settings(cls, settings: dict | None = None) -> "FetchConfig":
        if settings is None:
            settings = get_settings()
        return cls(
            connect_timeout=float(
                settings.get("fetch_connect_timeout", DEFAULT_CONNECT_TIMEOUT)
            ),
            read_timeout=float(
                settings.get("fetch_read_timeout", DEFAULT_READ_TIMEOUT)
            ),
            max_retries=int(
                settings.get("fetch_max_retries", DEFAULT_MAX_RETRIES)
            ),
            max_seconds_per_url=float(
                settings.get(
                    "fetch_max_seconds_per_url", DEFAULT_MAX_SECONDS_PER_URL
                )
            ),
        )


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """Result of one fetch, shaped for the pipeline to persist.

    status is either "fetched" or "failed".
    content_type is one of "html", "pdf", "scanned_pdf", "unknown", or None
    (when we never got as far as classifying the body).
    extractor is "trafilatura" or "fallback" for HTML extracted with text
    mode, None otherwise.
    raw_content is the raw response bytes when a successful body was
    received; it is populated in both modes and may be None on failure.
    """

    candidate_id: int | None = None
    url: str = ""
    final_url: str | None = None
    status: str = "failed"
    text: str | None = None
    text_path: str | None = None
    content_type: str | None = None
    content_hash: str | None = None
    language: str | None = None
    http_status: int | None = None
    failure_reason: str | None = None
    error_class: str | None = None
    extractor: str | None = None
    raw_content: bytes | None = None

    def to_candidate_update(self, fetched_at: str) -> dict:
        """Return the dict of candidates-column values to persist."""
        return {
            "fetched_at": fetched_at,
            "stage": self.status,
            "failure_reason": self.failure_reason,
            "text_path": self.text_path,
            "content_hash": self.content_hash,
            "language": self.language,
        }


# ---------------------------------------------------------------------------
# Per-host rate limiter
# ---------------------------------------------------------------------------

class HostRateLimiter:
    """Serialize requests to the same host with at least min_interval seconds apart.

    Different hosts run in parallel. Callers across threads share one instance.
    Intentionally identical in behaviour to scout.audit.HostRateLimiter so the
    orchestrator can pass a single instance to both stages.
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
# Language detection
# ---------------------------------------------------------------------------

_THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
_KHMER_RE = re.compile(r"[\u1780-\u17FF]")
_LAO_RE = re.compile(r"[\u0E80-\u0EFF]")
_MYANMAR_RE = re.compile(r"[\u1000-\u109F]")

_TETUM_MARKERS = frozenset({
    "ne'e", "ne\u2019e", "ne\u2018e",
    "husi", "tanba", "nebe", "teb-tebes",
    "karik", "obrigadu", "sira",
})

_MALAY_DISTINCTIVE = frozenset({
    "baharu",
    "antarabangsa",
    "kewangan",
    "ialah",
    "kerana",
    "bahawa",
    "menubuhkan",
    "memperuntukkan",
})

_INDONESIAN_DISTINCTIVE = frozenset({
    "kebijakan",
    "berkelanjutan",
    "keuangan",
    "adalah",
    "karena",
    "bahwa",
    "mendirikan",
    "mengalokasikan",
})

_WORD_RE = re.compile(r"[\w'\u2019\u2018-]+")


def _looks_like_tetum(sample: str) -> bool:
    words = set(_WORD_RE.findall(sample.lower()))
    return len(words & _TETUM_MARKERS) >= 2


def _count_markers(sample: str, markers: frozenset[str]) -> int:
    words = set(_WORD_RE.findall(sample.lower()))
    return len(words & markers)


def detect_language(text: str | None) -> str | None:
    """Return an ISO 639-1 language code, or None when detection is impossible.

    Order of operations:

    1. Script detection (Thai, Khmer, Lao, Burmese) runs FIRST.
    2. Tetum marker words: also before the length gate.
    3. Length gate for statistical detection only.
    4. Malay vs Indonesian disambiguation.
    5. langdetect (seeded for determinism).
    6. Empty / unclassifiable -> None.
    """
    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    sample = stripped[:LANG_SAMPLE_CHARS]

    if _THAI_RE.search(sample):
        return "th"
    if _KHMER_RE.search(sample):
        return "km"
    if _LAO_RE.search(sample):
        return "lo"
    if _MYANMAR_RE.search(sample):
        return "my"

    if _looks_like_tetum(sample):
        return "tet"

    if len(stripped) < MIN_TEXT_CHARS:
        return None

    malay_hits = _count_markers(sample, _MALAY_DISTINCTIVE)
    indo_hits = _count_markers(sample, _INDONESIAN_DISTINCTIVE)
    if malay_hits >= 1 and indo_hits == 0:
        return "ms"
    if indo_hits >= 1 and malay_hits == 0:
        return "id"

    try:
        code = detect(sample)
    except LangDetectException:
        return None
    except Exception:
        return None
    if not code:
        return None
    return code.split("-")[0].lower()


# ---------------------------------------------------------------------------
# Content-type
# ---------------------------------------------------------------------------

def _content_type_from_response(
    response: requests.Response, url: str, final_url: str | None
) -> str:
    ctype = (response.headers.get("Content-Type") or "").lower()
    for u in (url, final_url or ""):
        if u.split("?")[0].lower().endswith(".pdf"):
            return "pdf"
    if "pdf" in ctype:
        return "pdf"
    if "html" in ctype:
        return "html"
    if not ctype or "text/" in ctype or "xml" in ctype:
        return "html"
    return "unknown"


# ---------------------------------------------------------------------------
# Robots
# ---------------------------------------------------------------------------

def _check_robots(
    url: str,
    rate_limiter: HostRateLimiter,
    config: FetchConfig,
    session: requests.Session,
) -> tuple[bool, str]:
    """Return (allowed, reason). reason is "" when allowed.

    Permissive on robots unreachable or malformed; only an explicit
    Disallow blocks the fetch.
    """
    host = urlutil.derive_domain(url)
    if not host:
        return False, "Empty host"
    robots_url = f"https://{host}/robots.txt"
    rate_limiter.wait(host)
    try:
        resp = session.get(
            robots_url,
            timeout=(config.connect_timeout, config.read_timeout),
            headers={"User-Agent": USER_AGENT},
            allow_redirects=True,
        )
    except requests.RequestException:
        return True, "robots_unreachable"
    if resp.status_code >= 400:
        return True, "robots_none"
    try:
        rp = RobotFileParser()
        rp.parse((resp.text or "").splitlines())
        if not rp.can_fetch(USER_AGENT, url):
            log.info(
                "ROBOTS_BLOCKED url=%s (User-Agent disallowed by robots.txt)",
                url,
            )
            return False, "robots_disallowed"
    except Exception:
        return True, "robots_unparseable"
    return True, ""


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _extract_pdf_text(content: bytes) -> tuple[str, bool]:
    """Return (text, is_scanned). is_scanned is True when no text was found."""
    try:
        reader = PdfReader(io.BytesIO(content or b""))
    except Exception as exc:
        log.warning("PDF parse error: %s", exc)
        return "", True
    chunks: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if page_text.strip():
            chunks.append(page_text)
    text = "\n".join(chunks).strip()
    return text, not bool(text)


def _extract_html_fallback(html: str) -> str:
    """Strip script / style / nav / noscript and return the visible text."""
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:
        return ""
    for tag in soup(["script", "style", "nav", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def _extract_html_text(html: str, url: str) -> tuple[str, str]:
    """Return (text, extractor). extractor is "trafilatura" or "fallback"."""
    traf_text = ""
    try:
        out = trafilatura.extract(
            html,
            url=url,
            include_tables=True,
            include_comments=False,
        )
        traf_text = (out or "").strip()
    except Exception as exc:
        log.warning("trafilatura error: %s", exc)
        traf_text = ""

    if len(traf_text) >= MIN_TEXT_CHARS:
        return traf_text, "trafilatura"

    fallback_text = _extract_html_fallback(html).strip()
    if len(fallback_text) >= MIN_TEXT_CHARS:
        return fallback_text, "fallback"

    if len(traf_text) >= len(fallback_text):
        return traf_text, "trafilatura"
    return fallback_text, "fallback"


# ---------------------------------------------------------------------------
# Hash + save
# ---------------------------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


def _sha256_bytes(data: bytes | None) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def _save_text(candidate_id: int | None, text: str) -> str:
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)
    name = (
        f"{candidate_id}.txt"
        if candidate_id is not None
        else f"tmp_{int(time.time() * 1000)}.txt"
    )
    path = TEXTS_DIR / name
    path.write_text(text, encoding="utf-8")
    try:
        rel = path.relative_to(REPO_ROOT)
    except ValueError:
        rel = path
    return str(rel)


# ---------------------------------------------------------------------------
# Retry helpers
# ---------------------------------------------------------------------------

def _should_retry_status(status_code: int) -> bool:
    if status_code == 429:
        return True
    if 500 <= status_code < 600:
        return True
    return False


def _parse_retry_after(headers) -> float | None:
    """Return delay in seconds from a Retry-After header, or None."""
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    raw_str = str(raw).strip()
    try:
        return max(0.0, float(raw_str))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw_str)
        if dt is None:
            return None
        import datetime as _dt
        now = _dt.datetime.now(_dt.timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return max(0.0, (dt - now).total_seconds())
    except Exception:
        return None


def _is_ssl_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.exceptions.SSLError):
        return True
    msg = str(exc).lower()
    return "ssl" in msg or "certificate" in msg


def _is_connection_reset(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "reset" in msg
        or "connection aborted" in msg
        or "connection broken" in msg
    )


# ---------------------------------------------------------------------------
# The main fetch
# ---------------------------------------------------------------------------

def fetch(
    url: str,
    rate_limiter: HostRateLimiter,
    candidate_id: int | None = None,
    session: requests.Session | None = None,
    config: FetchConfig | None = None,
    extract_text: bool = True,
) -> Document:
    """Fetch a URL politely. Never raises for network issues.

    When extract_text is True (default) the response body is run through
    trafilatura / pypdf and Document.text, .language, .extractor and
    .text_path are populated.

    When extract_text is False, extraction is skipped and the raw response
    bytes are stored on Document.raw_content. This is the mode used by
    discovery adapters that need the original feed / sitemap / HTML.

    In both modes, Document.content_hash is set: the sha256 of the extracted
    text in text mode, or of the raw bytes in raw mode.
    """
    if config is None:
        config = FetchConfig.from_settings()

    doc = Document(candidate_id=candidate_id, url=url)

    if not url or not urlutil.derive_domain(url):
        doc.failure_reason = "Empty or invalid URL"
        doc.error_class = "invalid_url"
        log.info("FETCH url=%r status=failed reason=invalid_url", url)
        return doc

    started = time.monotonic()
    try:
        _run_fetch(doc, url, rate_limiter, session, config, started, extract_text)
    finally:
        elapsed = time.monotonic() - started
        log.info(
            "FETCH url=%s status=%s http=%s ctype=%s lang=%s "
            "elapsed=%.2fs extractor=%s reason=%s",
            url,
            doc.status,
            doc.http_status,
            doc.content_type,
            doc.language,
            elapsed,
            doc.extractor,
            doc.failure_reason,
        )
    return doc


def _run_fetch(
    doc: Document,
    url: str,
    rate_limiter: HostRateLimiter,
    session: requests.Session | None,
    config: FetchConfig,
    started: float,
    extract_text: bool,
) -> None:
    """Do the actual work. Mutates `doc`. Never raises for network issues."""
    if session is None:
        session = requests.Session()

    allowed, reason = _check_robots(url, rate_limiter, config, session)
    if not allowed:
        doc.failure_reason = reason
        doc.error_class = "robots_disallowed"
        return

    max_attempts = config.max_retries + 1
    attempts_made = 0
    last_reason = ""
    last_error_class = "unknown"
    host = urlutil.derive_domain(url)
    resp: requests.Response | None = None

    while True:
        if attempts_made >= max_attempts:
            break
        if time.monotonic() - started > config.max_seconds_per_url:
            doc.failure_reason = "Time cap exceeded before next attempt"
            doc.error_class = "time_cap_exceeded"
            return

        attempts_made += 1
        rate_limiter.wait(host)
        resp = None

        try:
            resp = session.get(
                url,
                timeout=(config.connect_timeout, config.read_timeout),
                headers={"User-Agent": USER_AGENT},
                allow_redirects=True,
            )
        except requests.exceptions.SSLError as exc:
            doc.failure_reason = f"SSL error: {exc}"
            doc.error_class = "ssl_error"
            return
        except requests.Timeout as exc:
            last_reason = f"Timeout: {exc}"
            last_error_class = "timeout"
        except requests.ConnectionError as exc:
            if _is_ssl_error(exc):
                doc.failure_reason = f"SSL error: {exc}"
                doc.error_class = "ssl_error"
                return
            if _is_connection_reset(exc):
                last_reason = f"Connection reset: {exc}"
                last_error_class = "connection_reset"
            else:
                last_reason = f"Connection error: {exc}"
                last_error_class = "connection_error"
        except requests.RequestException as exc:
            doc.failure_reason = f"Request error: {exc}"
            doc.error_class = "request_error"
            return
        else:
            doc.http_status = resp.status_code
            if resp.status_code < 400:
                _process_response(doc, resp, url, extract_text)
                return
            if not _should_retry_status(resp.status_code):
                doc.failure_reason = f"HTTP {resp.status_code}"
                doc.error_class = "http_error"
                return
            last_reason = f"HTTP {resp.status_code}"
            last_error_class = "http_retry"

        if attempts_made >= max_attempts:
            break

        retry_after = (
            _parse_retry_after(resp.headers) if resp is not None else None
        )
        if retry_after is not None:
            delay = retry_after
        else:
            idx = attempts_made - 1
            if idx < len(config.backoff_seconds):
                delay = config.backoff_seconds[idx]
            else:
                delay = config.backoff_seconds[-1]

        if time.monotonic() - started + delay > config.max_seconds_per_url:
            doc.failure_reason = (
                f"{last_reason}; backoff {delay:g}s would exceed time cap"
            )
            doc.error_class = "time_cap_exceeded"
            return

        log.info(
            "RETRY url=%s attempt=%d/%d wait=%.1fs reason=%s",
            url,
            attempts_made,
            max_attempts,
            delay,
            last_reason,
        )
        time.sleep(delay)

    doc.failure_reason = last_reason or "Max retries exceeded"
    doc.error_class = last_error_class


def _process_response(
    doc: Document,
    resp: requests.Response,
    url: str,
    extract_text: bool,
) -> None:
    """Fill in Document fields for a successful response."""
    doc.final_url = resp.url or url
    ctype = _content_type_from_response(resp, url, doc.final_url)
    doc.content_type = ctype
    doc.raw_content = resp.content

    if not extract_text:
        # Raw mode: no extraction, hash the raw bytes, mark as fetched.
        doc.content_hash = _sha256_bytes(resp.content)
        doc.status = "fetched"
        return

    if ctype == "pdf":
        text, is_scanned = _extract_pdf_text(resp.content or b"")
        if is_scanned:
            doc.content_type = "scanned_pdf"
            doc.failure_reason = "PDF appears scanned (no extractable text)"
            doc.error_class = "scanned_pdf"
            return
        doc.content_type = "pdf"
    elif ctype == "html":
        text, extractor = _extract_html_text(resp.text or "", url)
        doc.content_type = "html"
        doc.extractor = extractor
        stripped = text.strip()
        if len(stripped) < MIN_TEXT_CHARS:
            doc.failure_reason = (
                f"HTML had no extractable text "
                f"(extractor={extractor}, chars={len(stripped)})"
            )
            doc.error_class = "no_text"
            return
    else:
        doc.content_type = "unknown"
        doc.failure_reason = (
            f"Unsupported content type: "
            f"{resp.headers.get('Content-Type')!r}"
        )
        doc.error_class = "unsupported_content"
        return

    doc.text = text
    doc.content_hash = _sha256(text)
    doc.language = detect_language(text)
    doc.text_path = _save_text(doc.candidate_id, text)
    doc.status = "fetched"