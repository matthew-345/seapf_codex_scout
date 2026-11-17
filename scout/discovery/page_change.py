"""Page-change discovery adapter.

Watches a page's link list and reports links that are new since the last
run. Designed for Tier 1 government sites that do not publish RSS or a
sitemap.

How it works
------------
1. Fetch the source URL via scout.fetch.fetch(extract_text=False), so
   robots, rate limiting, retries and the time cap all apply.
2. Extract every http(s) link on the page, resolved to absolute URLs via
   urljoin, deduplicated by canonical form, and capped at MAX_LINKS.
3. Compare against the previous link set stored in
   data/page_state/<source_id>.json.
4. Return Candidates for links that were not in the previous set.
5. Write the new link set back to the state file (atomic write).

First run behaviour
-------------------
Controlled by config/prefilter.yaml key
page_change_first_run_baseline_only (default: true).

- When true (recommended): on a source's first run (no state file yet),
  the adapter records the current link set as a baseline, writes the state
  file, and returns NO candidates. Health is "baseline". Later runs return
  only links not seen before. This avoids flooding the pipeline with every
  link on a page the first time the source is seen.
- When false: the adapter returns every current link (up to MAX_LINKS) as
  candidates and writes the baseline. Health is "ok". This is the old
  behaviour and is not recommended for real sources.

State file location
-------------------
Default:  data/page_state/<source_id>.json
Override: PAGE_STATE_DIR environment variable, or the state_dir
          constructor argument (used by tests).

The state file is a small JSON object:
    {"url": "<final page url>",
     "link_hash": "<sha256 of sorted canonicals>",
     "links": ["<canonical>", ...],
     "fetched_at": "<iso8601>"}

Corrupt state files are treated as missing; a warning is logged. Writes
are atomic (temp file + rename) so an interrupted run cannot leave a
half-written state file behind.

Link filtering
--------------
- javascript:, mailto:, tel:, data:, and pure-fragment (#foo) hrefs are
  skipped.
- The page's own URL (as reached after redirects) is skipped to avoid
  reporting a self-link every run.
- Anchors that resolve to the same URL by urljoin are deduplicated by
  canonical form.
- Anchor text is captured as the candidate title, which the prefilter's
  Tier 3 headline check can use (unlike sitemap candidates, which have
  no title).

Health values emitted by this adapter:

- ok              — page fetched and at least one new candidate found
                    (or, when baseline_only is disabled, a first run that
                    returned every current link)
- baseline        — first run with baseline_only enabled: the state file
                    was written and no candidates were returned
- empty           — page fetched but no new links since the last run
- unreachable     — the fetch failed (any error class; see .reason)
- not_configured  — no url configured, ineligible source
                    (out_of_scope / duplicate), or country is on the
                    scope-exclusion list (Australia, New Zealand)
- error           — unexpected exception (defensive)
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from scout.config import REPO_ROOT, get_prefilter_config
from scout.discovery.base import (
    HEALTH_BASELINE,
    HEALTH_EMPTY,
    HEALTH_ERROR,
    HEALTH_NOT_CONFIGURED,
    HEALTH_OK,
    HEALTH_UNREACHABLE,
    Candidate,
    DiscoveryResult,
    is_eligible,
    make_candidate,
    read_field,
    source_country,
)
from scout.fetch import FetchConfig, fetch
from scout.log import get_logger
from scout.urlutil import normalize_url


log = get_logger("discovery.page_change")

ADAPTER_NAME = "page_change"
DEFAULT_STATE_DIR = REPO_ROOT / "data" / "page_state"

# A cap on how many links to consider per source per run. Real government
# homepages can have hundreds of anchors (nav bars, footers, tag clouds).
# The prefilter is a safety net, but capping here keeps memory and state
# files bounded. Adjust if a specific source routinely exceeds this.
MAX_LINKS = 200

_EXCLUDED_COUNTRIES = frozenset({"australia", "new zealand"})

# href prefixes that are never real candidate links.
_SKIP_PREFIXES = ("javascript:", "mailto:", "tel:", "data:", "#")


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _state_path(state_dir: Path, source_id: int | None) -> Path:
    key = source_id if source_id is not None else 0
    return state_dir / f"{key}.json"


def _load_state(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        log.warning("Could not read page state %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        log.warning("Page state %s is not a JSON object; ignoring", path)
        return None
    return data


def _save_state(path: Path, data: dict) -> None:
    """Atomic write: temp file then rename, so a crash cannot half-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Link extraction
# ---------------------------------------------------------------------------

def _extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Return [(absolute_url, anchor_text), ...] from the page HTML."""
    results: list[tuple[str, str]] = []
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:
        return results
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        lower = href.lower()
        if any(lower.startswith(prefix) for prefix in _SKIP_PREFIXES):
            continue
        try:
            abs_url = urljoin(base_url, href)
        except Exception:
            continue
        if not (
            abs_url.lower().startswith("http://")
            or abs_url.lower().startswith("https://")
        ):
            continue
        text = a.get_text(separator=" ", strip=True)
        results.append((abs_url, text))
    return results


def _canonical_dedupe(
    items: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for url, text in items:
        canon = normalize_url(url)
        if canon in seen:
            continue
        seen.add(canon)
        out.append((url, text))
    return out


def _hash_links(canonicals: list[str]) -> str:
    joined = "\n".join(sorted(canonicals))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class PageChangeAdapter:
    """Discover new candidates from a page's link list since the last run."""

    name = ADAPTER_NAME

    def __init__(
        self,
        state_dir: Path | str | None = None,
        baseline_only: bool | None = None,
    ) -> None:
        if state_dir is None:
            env_value = os.getenv("PAGE_STATE_DIR", "").strip()
            state_dir = env_value or DEFAULT_STATE_DIR
        self.state_dir: Path = Path(state_dir)
        if baseline_only is None:
            baseline_only = bool(
                get_prefilter_config().get(
                    "page_change_first_run_baseline_only", True
                )
            )
        self.baseline_only: bool = baseline_only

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

        url = read_field(source, "url")
        if not url:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_NOT_CONFIGURED,
                reason="no url configured for this source",
            )

        config = FetchConfig.from_settings()
        doc = fetch(
            url,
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

        page_url = doc.final_url or url
        try:
            raw_html = (doc.raw_content or b"").decode("utf-8", "ignore")
        except Exception:
            raw_html = ""

        links_with_titles = _canonical_dedupe(_extract_links(raw_html, page_url))
        if not links_with_titles:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_EMPTY,
                reason="page has no usable links",
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        # Cap to avoid memory blowup and overwhelming the prefilter.
        capped = links_with_titles[:MAX_LINKS]
        if len(links_with_titles) > MAX_LINKS:
            log.info(
                "page_change: %s has %d links; capping at %d",
                page_url,
                len(links_with_titles),
                MAX_LINKS,
            )

        canonicals = [normalize_url(u) for u, _ in capped]
        new_hash = _hash_links(canonicals)

        state_path = _state_path(self.state_dir, source_id)
        previous = _load_state(state_path)
        first_run = previous is None

        # Baseline-only first run: record the state file, return no
        # candidates. Health "baseline" makes the intent visible in the run
        # report and in sources.health.
        if first_run and self.baseline_only:
            _save_state(state_path, {
                "url": page_url,
                "link_hash": new_hash,
                "links": canonicals,
                "fetched_at": _utcnow(),
            })
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_BASELINE,
                reason=(
                    "first run: baseline recorded, no candidates "
                    f"({len(canonicals)} link(s) in baseline)"
                ),
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        previous_canonicals: set[str] = set()
        if previous is not None:
            stored_links = previous.get("links")
            if isinstance(stored_links, list):
                previous_canonicals = {
                    str(x) for x in stored_links if x
                }

        # Fast path: identical link list to last run.
        if (
            previous is not None
            and previous.get("link_hash") == new_hash
        ):
            _save_state(state_path, {
                "url": page_url,
                "link_hash": new_hash,
                "links": canonicals,
                "fetched_at": _utcnow(),
            })
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_EMPTY,
                reason="no changes since last run",
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        # Diff: build candidates for links not seen in the previous state.
        page_canonical = normalize_url(page_url)
        candidates: list[Candidate] = []
        added_canonicals: set[str] = set()
        for raw_url, anchor in capped:
            canon = normalize_url(raw_url)
            if canon == page_canonical:
                continue
            if canon in previous_canonicals:
                continue
            if canon in added_canonicals:
                continue
            added_canonicals.add(canon)
            cand = make_candidate(
                source_id=source_id,
                url=raw_url,
                title=anchor,
                published_at=None,
                discovered_via=ADAPTER_NAME,
            )
            if cand is not None:
                candidates.append(cand)

        # Save the new baseline even if no candidates were produced (some
        # links may have been removed, so the hash changed but nothing is new).
        _save_state(state_path, {
            "url": page_url,
            "link_hash": new_hash,
            "links": canonicals,
            "fetched_at": _utcnow(),
        })

        if not candidates:
            return DiscoveryResult(
                source_id=source_id,
                health=HEALTH_EMPTY,
                reason="link set changed but no new links",
                http_status=doc.http_status,
                final_url=doc.final_url,
            )

        # In baseline_only mode, first_run never reaches here (we returned
        # above). So `first_run` below can only be True when baseline_only
        # is False; that is the legacy "return all links" path.
        if first_run:
            reason = (
                f"first run for this source; returning all "
                f"{len(candidates)} current link(s) as baseline "
                f"(baseline_only disabled)"
            )
        else:
            reason = f"{len(candidates)} new link(s) since last run"

        return DiscoveryResult(
            source_id=source_id,
            health=HEALTH_OK,
            candidates=candidates,
            reason=reason,
            http_status=doc.http_status,
            final_url=doc.final_url,
        )