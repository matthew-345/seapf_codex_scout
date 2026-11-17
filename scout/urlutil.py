"""URL and name normalization helpers."""
from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_KEYS = frozenset(
    {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "yclid"}
)
_TRACKING_PREFIXES = ("utm_",)


def _is_tracking(key: str) -> bool:
    lower = key.lower()
    if lower in _TRACKING_KEYS:
        return True
    return any(lower.startswith(prefix) for prefix in _TRACKING_PREFIXES)


def normalize_url(url: str) -> str:
    """Normalize a URL for deduplication.

    - lowercases scheme and host, strips leading "www."
    - drops default ports
    - drops tracking query parameters and the fragment
    - removes a trailing slash on non-root paths
    - sorts remaining query parameters
    """
    if not url:
        return ""
    raw = url.strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "http://" + raw

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    netloc = host
    if port and not (
        (scheme == "http" and port == 80)
        or (scheme == "https" and port == 443)
    ):
        netloc = f"{host}:{port}"

    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking(k)
    ]
    query = urlencode(sorted(query_pairs))

    return urlunsplit((scheme, netloc, path, query, ""))


def derive_domain(url: str) -> str:
    """Return the lowercase host without a leading 'www.' (empty if none)."""
    if not url:
        return ""
    raw = url.strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "http://" + raw
    host = (urlsplit(raw).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def normalize_name(name: str) -> str:
    """Return a whitespace-collapsed, lowercased version of a source name."""
    if not name:
        return ""
    text = name.strip().lower()
    return " ".join(text.split())