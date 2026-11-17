"""Discovery adapter interface, Candidate object, and shared helpers.

Every discovery adapter receives a source row (a mapping-like object such as
a dict or sqlite3.Row) and returns a DiscoveryResult: a small envelope
containing a health string and a list of Candidate objects.

Design rules
------------
- Adapters never raise for network, parsing or configuration problems.
  They return a DiscoveryResult with an appropriate health value and an
  optional reason string instead.
- A Candidate carries the minimum fields needed for a candidates row:
  source_id, url, title, published_at, discovered_via.
  source_id is None when the candidate came from the URL inbox, which is
  not tied to any registered source.
- canonical_url is a derived property that strips tracking parameters
  (utm_source, utm_medium, utm_campaign, and any other parameter recognised
  by scout.urlutil.normalize_url).
- Adapters must use scout.fetch.fetch for all HTTP calls, so the robots,
  rate limit, retry and time-cap rules apply uniformly. (fetch.py may need
  a small extension to expose raw response bytes for RSS / sitemap / page
  change; that decision is made before file 2 of this part.)
- Adding a new adapter must never require changes to any other stage.

Health vocabulary
-----------------
The sources.health column already uses these values from the audit stage:
  ok, redirected, blocked, unreachable, slow
Discovery extends the vocabulary with four values that only make sense for
a discovery run:
  empty            — the adapter ran fine but found no candidates
  not_configured   — the source is missing required config (e.g. no feed_url)
  error            — the adapter raised unexpectedly (defensive; should not
                     happen for a well-behaved adapter)
  baseline         — the adapter recorded a first-run baseline and
                     deliberately returned no candidates. Later runs will
                     return only links new since the baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from datetime import date, datetime
from typing import Any, Mapping, Protocol

from scout import urlutil


# ---------------------------------------------------------------------------
# Health vocabulary
# ---------------------------------------------------------------------------

HEALTH_OK = "ok"
HEALTH_REDIRECTED = "redirected"
HEALTH_BLOCKED = "blocked"
HEALTH_UNREACHABLE = "unreachable"
HEALTH_SLOW = "slow"
HEALTH_EMPTY = "empty"
HEALTH_NOT_CONFIGURED = "not_configured"
HEALTH_ERROR = "error"
HEALTH_BASELINE = "baseline"

ALL_HEALTH_VALUES: frozenset[str] = frozenset({
    HEALTH_OK,
    HEALTH_REDIRECTED,
    HEALTH_BLOCKED,
    HEALTH_UNREACHABLE,
    HEALTH_SLOW,
    HEALTH_EMPTY,
    HEALTH_NOT_CONFIGURED,
    HEALTH_ERROR,
    HEALTH_BASELINE,
})


# ---------------------------------------------------------------------------
# Data objects
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """A single candidate document discovered by an adapter.

    source_id may be None for candidates from the URL inbox, which are not
    tied to any registered source.

    published_at is a date string in YYYY-MM-DD form when the adapter could
    determine one, else None. The prefilter uses it for the lookback window;
    a candidate with no date passes through and is judged by the classifier
    later, which can read the publication date out of the fetched text.
    """

    source_id: int | None
    url: str
    title: str
    published_at: str | None
    discovered_via: str  # one of: "rss", "sitemap", "page_change", "inbox"

    @property
    def canonical_url(self) -> str:
        return urlutil.normalize_url(self.url)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "url": self.url,
            "canonical_url": self.canonical_url,
            "title": self.title,
            "published_at": self.published_at,
            "discovered_via": self.discovered_via,
        }


@dataclass
class DiscoveryResult:
    """The envelope returned by every adapter.

    health is a value from the vocabulary above and will be written to the
    sources.health column by the pipeline (or ignored for inbox candidates).
    reason is free-text used in the log line and in sources.audit_notes.
    http_status and final_url are optional diagnostics; adapters should fill
    them when a single HTTP request dominated the discovery run.
    """

    source_id: int | None
    health: str
    candidates: list[Candidate] = dataclass_field(default_factory=list)
    reason: str | None = None
    http_status: int | None = None
    final_url: str | None = None

    def is_healthy(self) -> bool:
        return self.health in (
            HEALTH_OK,
            HEALTH_REDIRECTED,
            HEALTH_EMPTY,
            HEALTH_BASELINE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "health": self.health,
            "reason": self.reason,
            "http_status": self.http_status,
            "final_url": self.final_url,
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ---------------------------------------------------------------------------
# Adapter protocol
# ---------------------------------------------------------------------------

class Adapter(Protocol):
    """Interface every discovery adapter must satisfy.

    Adding a new adapter must never require changes to any other stage.
    """

    name: str

    def discover(
        self,
        source: Mapping[str, Any],
        *,
        rate_limiter: Any,
        session: Any = None,
    ) -> DiscoveryResult:
        ...


# ---------------------------------------------------------------------------
# Helpers shared by adapters
# ---------------------------------------------------------------------------

def read_field(
    source: Mapping[str, Any], key: str, default: Any = None
) -> Any:
    """Read a field from a source row (dict, sqlite3.Row, or mapping) safely.

    Returns `default` when the field is missing or None.
    """
    try:
        value = source[key]
    except (KeyError, IndexError, TypeError):
        return default
    if value is None:
        return default
    return value


def source_flags(source: Mapping[str, Any]) -> list[str]:
    """Return the source's flags as a clean list of strings."""
    raw = read_field(source, "flags", "") or ""
    return [f.strip() for f in str(raw).split(",") if f.strip()]


def is_out_of_scope(source: Mapping[str, Any]) -> bool:
    """True when the source is flagged out_of_scope."""
    return "out_of_scope" in source_flags(source)


def is_duplicate(source: Mapping[str, Any]) -> bool:
    """True when the source is marked as a duplicate of another source."""
    return read_field(source, "is_duplicate_of") is not None


def is_eligible(source: Mapping[str, Any]) -> bool:
    """True when this source should be discovered from at all."""
    return not is_out_of_scope(source) and not is_duplicate(source)


def source_tier(source: Mapping[str, Any]) -> str | None:
    """Return the confirmed tier if set, else the suggested tier, else None."""
    tier = read_field(source, "tier")
    if tier:
        return str(tier).strip()
    suggested = read_field(source, "tier_suggested")
    if suggested:
        return str(suggested).strip()
    return None


def source_country(source: Mapping[str, Any]) -> str | None:
    """Return the source's mapped country name, or None."""
    country = read_field(source, "country")
    if country:
        return str(country).strip()
    return None


def utc_now_iso() -> str:
    """Return the current UTC timestamp in the format used elsewhere in Codex Scout."""
    return datetime.now().astimezone().astimezone(
        tz=datetime.now().astimezone().tzinfo
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_published_date(value: Any) -> str | None:
    """Best-effort normalization of a published-date value to YYYY-MM-DD.

    Handles datetime / date objects, ISO 8601 strings (with or without
    timezone), the YYYY-MM-DD prefix of any timestamp, and nothing else.
    Returns None when the value cannot be interpreted.

    Adapters that already receive a parsed struct_time (feedparser) should
    construct the date themselves; this helper is for raw string values.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    s = str(value).strip()
    if not s:
        return None
    # ISO 8601 / RFC 3339 first; tolerate trailing Z.
    iso = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d")
    except ValueError:
        pass
    # Bare YYYY-MM-DD prefix of a longer string.
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            return date(int(s[:4]), int(s[5:7]), int(s[8:10])).strftime(
                "%Y-%m-%d"
            )
        except ValueError:
            return None
    return None


def make_candidate(
    source_id: int | None,
    url: str,
    title: str,
    published_at: str | None,
    discovered_via: str,
) -> Candidate | None:
    """Build a Candidate, returning None when required fields are missing.

    A candidate is only useful when it has a URL; title and published_at may
    be empty. Callers can filter the None results out.
    """
    url_clean = (url or "").strip()
    if not url_clean:
        return None
    return Candidate(
        source_id=source_id,
        url=url_clean,
        title=(title or "").strip(),
        published_at=published_at,
        discovered_via=discovered_via,
    )