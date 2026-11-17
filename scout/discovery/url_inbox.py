"""URL inbox discovery adapter.

Reads URLs the user pasted into data/url_inbox.txt and turns them into
Candidate objects tagged with discovered_via="inbox".

File format
-----------
- One URL per line.
- Lines whose first non-whitespace character is "#" are comments.
- Blank lines and whitespace-only lines are ignored.
- Only http:// and https:// URLs are accepted. Anything else is skipped
  and logged; a malformed paste never crashes the run.
- Duplicate URLs are deduplicated by canonical form (tracking parameters
  stripped by scout.urlutil.normalize_url), so pasting the same link twice
  produces one candidate.

The file is intentionally minimal: no titles, no dates, no CSV. The fetch
and classification stages downstream fill in everything else from the real
document, which is more reliable than a hand-typed guess in the inbox.

Where the inbox lives
---------------------
Default:  data/url_inbox.txt
Override: URL_INBOX_PATH environment variable, or the inbox_path
          constructor argument (used by tests).

How the pipeline uses this adapter
----------------------------------
The inbox is NOT tied to any registered source. The pipeline calls
UrlInboxAdapter.discover() ONCE per run, outside the per-source loop.
source_id on every inbox candidate is None.

Lifetime of the file
--------------------
This adapter does NOT delete, move or truncate the inbox file. URLs that
have already been processed are removed from future runs by the prefilter's
dedupe (they are already in the candidates table). When the user wants to
clear the inbox, they delete the file. A clear_inbox() helper is provided
so the Streamlit UI can do the same thing with a button.

Health values emitted by this adapter:

- ok              — the file exists and produced at least one candidate
- empty           — the file exists but had no usable URLs
- not_configured  — the file does not exist (normal on first run)
- error           — the file exists but could not be read (permissions,
                    encoding, etc.)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from scout.config import REPO_ROOT
from scout.discovery.base import (
    HEALTH_EMPTY,
    HEALTH_ERROR,
    HEALTH_NOT_CONFIGURED,
    HEALTH_OK,
    Candidate,
    DiscoveryResult,
    make_candidate,
)
from scout.log import get_logger
from scout.urlutil import normalize_url


log = get_logger("discovery.url_inbox")

ADAPTER_NAME = "inbox"
DEFAULT_INBOX_PATH = REPO_ROOT / "data" / "url_inbox.txt"


def _is_http_url(url: str) -> bool:
    lower = url.lower()
    return lower.startswith("http://") or lower.startswith("https://")


class UrlInboxAdapter:
    """Turn URLs pasted into data/url_inbox.txt into Candidates.

    The Adapter protocol requires a `discover(source, ...)` method, but the
    inbox is not tied to any registered source. The `source` argument is
    accepted (and ignored) so this adapter is interchangeable with the
    per-source adapters from the pipeline's point of view.
    """

    name = ADAPTER_NAME

    def __init__(self, inbox_path: Path | str | None = None) -> None:
        if inbox_path is None:
            env_value = os.getenv("URL_INBOX_PATH", "").strip()
            inbox_path = env_value or DEFAULT_INBOX_PATH
        self.inbox_path: Path = Path(inbox_path)

    # ------------------------------------------------------------------
    # Adapter protocol
    # ------------------------------------------------------------------

    def discover(
        self,
        source: Mapping[str, Any] | None = None,
        *,
        rate_limiter: Any = None,
        session: Any = None,
    ) -> DiscoveryResult:
        """Read the inbox file. `source` and the network args are ignored."""
        try:
            return self._read_inbox()
        except Exception as exc:  # defensive; should not happen for well-behaved input
            return DiscoveryResult(
                source_id=None,
                health=HEALTH_ERROR,
                reason=f"unexpected error: {exc!r}",
            )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _read_inbox(self) -> DiscoveryResult:
        if not self.inbox_path.exists():
            return DiscoveryResult(
                source_id=None,
                health=HEALTH_NOT_CONFIGURED,
                reason=f"inbox file not present at {self.inbox_path}",
            )

        try:
            raw = self.inbox_path.read_text(encoding="utf-8")
        except Exception as exc:
            return DiscoveryResult(
                source_id=None,
                health=HEALTH_ERROR,
                reason=f"could not read inbox: {exc!r}",
            )

        candidates: list[Candidate] = []
        seen_canonical: set[str] = set()
        skipped = 0

        for line_num, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                continue
            if not _is_http_url(stripped):
                log.info(
                    "Inbox line %d skipped: not an http(s) URL: %r",
                    line_num,
                    stripped,
                )
                skipped += 1
                continue

            canonical = normalize_url(stripped)
            if canonical in seen_canonical:
                log.info(
                    "Inbox line %d skipped: duplicate of an earlier line "
                    "after canonicalisation (%s)",
                    line_num,
                    canonical,
                )
                continue
            seen_canonical.add(canonical)

            cand = make_candidate(
                source_id=None,
                url=stripped,
                title="",
                published_at=None,
                discovered_via=ADAPTER_NAME,
            )
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            if skipped:
                reason = (
                    f"inbox file had {skipped} unusable entries and no usable URLs"
                )
            else:
                reason = "inbox file has no usable URLs"
            return DiscoveryResult(
                source_id=None,
                health=HEALTH_EMPTY,
                reason=reason,
            )

        return DiscoveryResult(
            source_id=None,
            health=HEALTH_OK,
            candidates=candidates,
        )


# ---------------------------------------------------------------------------
# Helpers for callers (Streamlit UI, CLI tools)
# ---------------------------------------------------------------------------

def clear_inbox(inbox_path: Path | str | None = None) -> bool:
    """Delete the inbox file. Returns True if a file was removed.

    Used by the Streamlit "URL inbox" page so a non-technical reviewer can
    clear the queue without using the terminal.
    """
    if inbox_path is None:
        env_value = os.getenv("URL_INBOX_PATH", "").strip()
        path = Path(env_value) if env_value else DEFAULT_INBOX_PATH
    else:
        path = Path(inbox_path)
    if path.exists():
        path.unlink()
        return True
    return False


def append_urls(
    urls: list[str],
    inbox_path: Path | str | None = None,
) -> int:
    """Append one or more URLs to the inbox file. Returns the number appended.

    Blank lines, non-http(s) URLs, and URLs already present in the file
    (by canonical form) are skipped, so calling this repeatedly is safe.
    Used by the Streamlit "paste links" page.
    """
    if inbox_path is None:
        env_value = os.getenv("URL_INBOX_PATH", "").strip()
        path = Path(env_value) if env_value else DEFAULT_INBOX_PATH
    else:
        path = Path(inbox_path)

    path.parent.mkdir(parents=True, exist_ok=True)

    existing_canonical: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                existing_canonical.add(normalize_url(s))

    appended = 0
    to_write: list[str] = []
    for raw in urls:
        url = (raw or "").strip()
        if not url or url.startswith("#"):
            continue
        if not _is_http_url(url):
            continue
        canonical = normalize_url(url)
        if canonical in existing_canonical:
            continue
        existing_canonical.add(canonical)
        to_write.append(url)
        appended += 1

    if to_write:
        with path.open("a", encoding="utf-8") as fh:
            for url in to_write:
                fh.write(url + "\n")

    return appended