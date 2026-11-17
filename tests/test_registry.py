"""Tests for the source registry. No network."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scout import db, registry


def _write_csv(path: Path, rows: list[list[str]], delimiter: str = ",") -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=delimiter)
        for row in rows:
            writer.writerow(row)


@pytest.fixture
def database(tmp_path: Path):
    db_path = tmp_path / "codex.db"
    with db.Database(db_path) as d:
        yield d


# ---------------------------------------------------------------------------
# Basic import
# ---------------------------------------------------------------------------

def test_import_inserts_with_flags_and_countries(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["FSM - Department of Finance", "Government Ministry", "https://fsm.gov.fm/finance"],
        ["Malaysia - Bernama", "News Agency", "https://www.bernama.com/"],
        ["Brunei - Prime Minister's Office", "Government Ministry", "https://www.pmo.gov.bn/"],
        ["Vietnam - ThuVienPhapLuat", "Legal Database", "https://thuvienphapluat.vn/"],
        ["No URL Source", "Media", ""],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["inserted"] == 5
    assert summary["updated"] == 0

    # FSM -> Micronesia via country_map
    row = database.query("SELECT * FROM sources WHERE name LIKE 'FSM%'")[0]
    assert row["country"] == "Micronesia"
    assert row["country_raw"] == "FSM"

    # Bernama: state_news_agency flag + state_controlled=1
    row = database.query("SELECT * FROM sources WHERE name LIKE '%Bernama%'")[0]
    assert row["state_controlled"] == 1
    assert "state_news_agency" in (row["flags"] or "")

    # Brunei: now mapped in config/country_map.yaml
    row = database.query("SELECT * FROM sources WHERE name LIKE 'Brunei%'")[0]
    assert row["country"] == "Brunei"
    assert row["country_raw"] == "Brunei"

    # ThuVienPhapLuat: commercial_database flag + note
    row = database.query("SELECT * FROM sources WHERE name LIKE '%ThuVienPhapLuat%'")[0]
    assert "commercial_database" in (row["flags"] or "")
    assert "Commercial database" in (row["notes"] or "")

    # No-URL row: method=manual + no_url flag
    row = database.query("SELECT * FROM sources WHERE name = 'No URL Source'")[0]
    assert row["method"] == "manual"
    assert "no_url" in (row["flags"] or "")

    # official_domain derived, www stripped
    row = database.query("SELECT * FROM sources WHERE name LIKE 'Brunei%'")[0]
    assert row["official_domain"] == "pmo.gov.bn"


def test_out_of_scope_countries_flagged(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["Australia - Treasury", "Ministry", "https://treasury.gov.au/"],
        ["New Zealand - Parliament", "Parliament", "https://parliament.nz/"],
    ])
    registry.import_sources(csv_path, database)
    for prefix in ["Australia", "New Zealand"]:
        row = database.query("SELECT * FROM sources WHERE name LIKE ?", [f"{prefix}%"])[0]
        assert "out_of_scope" in (row["flags"] or "")
        # Country intentionally NOT guessed
        assert row["country"] is None
        assert row["country_raw"] == prefix


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def test_duplicate_url_marked(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["Primary Source", "Ministry", "https://example.gov.bn/a"],
        ["Duplicate Source", "Ministry", "https://example.gov.bn/a"],
    ])
    registry.import_sources(csv_path, database)
    primary = database.query("SELECT * FROM sources WHERE name='Primary Source'")[0]
    dup = database.query("SELECT * FROM sources WHERE name='Duplicate Source'")[0]
    assert primary["is_duplicate_of"] is None
    assert dup["is_duplicate_of"] == primary["source_id"]
    # Both rows kept — nothing deleted
    total = database.query("SELECT COUNT(*) AS c FROM sources")[0]["c"]
    assert total == 2


def test_no_duplicate_when_urls_differ_after_normalization(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["A", "Ministry", "https://example.gov.bn/x"],
        ["B", "Ministry", "https://other.gov.bn/x"],
    ])
    registry.import_sources(csv_path, database)
    a = database.query("SELECT * FROM sources WHERE name='A'")[0]
    b = database.query("SELECT * FROM sources WHERE name='B'")[0]
    assert a["is_duplicate_of"] is None
    assert b["is_duplicate_of"] is None


# ---------------------------------------------------------------------------
# Re-import safety
# ---------------------------------------------------------------------------

def test_reimport_preserves_hand_set_tier_and_feed_url(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["Test Source", "Ministry", "https://example.gov.bn/"],
    ])
    registry.import_sources(csv_path, database)
    sid = database.query("SELECT * FROM sources WHERE name='Test Source'")[0]["source_id"]

    database.update("sources", {"source_id": sid}, {
        "tier": "1",
        "tier_confirmed": 1,
        "feed_url": "https://example.gov.bn/feed.xml",
    })

    registry.import_sources(csv_path, database)
    row = database.get("sources", {"source_id": sid})
    assert row["tier"] == "1"
    assert row["tier_confirmed"] == 1
    assert row["feed_url"] == "https://example.gov.bn/feed.xml"


def test_reimport_preserves_hand_set_method(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["No URL Test", "Ministry", ""],
    ])
    registry.import_sources(csv_path, database)
    row = database.query("SELECT * FROM sources WHERE name='No URL Test'")[0]
    assert row["method"] == "manual"
    sid = row["source_id"]
    database.update("sources", {"source_id": sid}, {"method": "rss"})
    registry.import_sources(csv_path, database)
    row = database.get("sources", {"source_id": sid})
    assert row["method"] == "rss"


def test_reimport_is_idempotent(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["One", "Ministry", "https://example.gov.bn/1"],
        ["Two", "Ministry", "https://example.gov.bn/2"],
    ])
    registry.import_sources(csv_path, database)
    registry.import_sources(csv_path, database)
    total = database.query("SELECT COUNT(*) AS c FROM sources")[0]["c"]
    assert total == 2


# ---------------------------------------------------------------------------
# CSV variants
# ---------------------------------------------------------------------------

def test_tab_separated_csv(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.tsv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["Tabs Source", "Ministry", "https://tabs.gov.bn/"],
    ], delimiter="\t")
    summary = registry.import_sources(csv_path, database)
    assert summary["inserted"] == 1
    row = database.query("SELECT * FROM sources WHERE name='Tabs Source'")[0]
    assert row["url"] == "https://tabs.gov.bn/"


def test_missing_column_raises_plain_english(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Wrong Name", "Type", "URL"],
        ["Test", "Ministry", "https://example.gov.bn/"],
    ])
    with pytest.raises(ValueError) as exc:
        registry.import_sources(csv_path, database)
    msg = str(exc.value)
    assert "Source Name" in msg
    assert "Wrong Name" in msg  # real columns are shown


def test_blank_rows_skipped(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["", "", ""],
        ["Real Source", "Ministry", "https://real.gov.bn/"],
        ["", "", ""],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["inserted"] == 1


# ---------------------------------------------------------------------------
# Country parser
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,expected",
    [
        ("Brunei - Prime Minister's Office", "Brunei"),
        ("FSM - Dept", "FSM"),
        ("Papua New Guinea – Treasury", "Papua New Guinea"),
        ("Vanuatu — Ministry", "Vanuatu"),
        ("No separator here", ""),
        ("", ""),
    ],
)
def test_extract_country_raw(name: str, expected: str) -> None:
    assert registry.extract_country_raw(name) == expected


# ---------------------------------------------------------------------------
# Report content
# ---------------------------------------------------------------------------

def test_report_contains_key_sections(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["FSM - Dept of Finance", "Ministry", "https://fsm.gov.fm/"],
        ["Malaysia - Bernama", "News Agency", "https://bernama.com/"],
        ["Malaysia - Bernama Duplicate", "News Agency", "https://bernama.com/"],
        ["Brunei - Unmapped", "Ministry", ""],
    ])
    summary = registry.import_sources(csv_path, database)
    report = summary["report"]
    for marker in (
        "CODEX SCOUT — SOURCE IMPORT REPORT",
        "IMPORT COUNTS",
        "Rows read from file",
        "Rows processed this import",
        "Rows skipped this import",
        "Rows in database (all sources)",
        "FEED COLUMN",
        "Rows with a Feed supplied",
        "BY COUNTRY",
        "BY TIER SUGGESTED",
        "BY METHOD",
        "ROWS WITH NO URL",
        "UNMAPPED COUNTRY PREFIXES",
        "DUPLICATES",
        "FLAGGED SOURCES WITH NOTES",
        "WANTED SOURCES MISSING",
    ):
        assert marker in report
    assert "Brunei" in report
    assert "Bernama" in report
    assert "Duplicate" in report or "duplicate" in report.lower()
    # Wanted sources list present in the report
    assert "Jakarta Post" in report


# ---------------------------------------------------------------------------
# Export round-trip
# ---------------------------------------------------------------------------

def test_import_from_export_applies_hand_edits(tmp_path: Path, database) -> None:
    # First: raw import
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["Editable Source", "Ministry", "https://example.gov.bn/"],
    ])
    registry.import_sources(csv_path, database)
    row = database.query("SELECT * FROM sources WHERE name='Editable Source'")[0]
    sid = row["source_id"]

    # Build an "edited" export in-memory
    export_path = tmp_path / "sources_export.csv"
    with export_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "source_id", "tier", "tier_confirmed", "method", "feed_url",
            "frequency", "state_controlled", "notes", "language",
        ])
        writer.writerow([sid, "1", "1", "rss", "https://example.gov.bn/feed.xml",
                         "daily", "0", "Hand-edited note.", "en"])

    summary = registry.import_sources(export_path, database, from_export=True)
    assert summary["updated"] == 1
    row = database.get("sources", {"source_id": sid})
    assert row["tier"] == "1"
    assert row["tier_confirmed"] == 1
    assert row["method"] == "rss"
    assert row["feed_url"] == "https://example.gov.bn/feed.xml"
    assert row["frequency"] == "daily"
    assert row["state_controlled"] == 0
    assert row["notes"] == "Hand-edited note."
    assert row["language"] == "en"


# ---------------------------------------------------------------------------
# Feed column (Part 2 extension)
# ---------------------------------------------------------------------------

def test_feed_column_sets_feed_url_and_method_rss(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Test Source", "Ministry", "https://example.gov.bn/",
         "https://example.gov.bn/feed.xml"],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["inserted"] == 1
    assert summary["feed_supplied_count"] == 1
    row = database.query("SELECT * FROM sources WHERE name='Test Source'")[0]
    assert row["feed_url"] == "https://example.gov.bn/feed.xml"
    assert row["method"] == "rss"


def test_feed_column_is_case_insensitive(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "FEED"],
        ["Lower Feed Col", "Ministry", "https://example.gov.bn/",
         "https://example.gov.bn/feed.xml"],
    ])
    registry.import_sources(csv_path, database)
    row = database.query("SELECT * FROM sources WHERE name='Lower Feed Col'")[0]
    assert row["feed_url"] == "https://example.gov.bn/feed.xml"
    assert row["method"] == "rss"


def test_missing_feed_column_still_works(tmp_path: Path, database) -> None:
    """A CSV with only the three required columns imports exactly as before."""
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL"],
        ["No Feed Col", "Ministry", "https://example.gov.bn/"],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["inserted"] == 1
    assert summary["feed_supplied_count"] == 0
    row = database.query("SELECT * FROM sources WHERE name='No Feed Col'")[0]
    assert row["feed_url"] is None
    # Method not set by the CSV; audit will suggest later.
    assert row["method"] is None


def test_dash_feed_treated_as_blank(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Dash Feed", "Ministry", "https://example.gov.bn/", "-"],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["feed_supplied_count"] == 0
    row = database.query("SELECT * FROM sources WHERE name='Dash Feed'")[0]
    assert row["feed_url"] is None
    assert "bad_feed" not in (row["flags"] or "")
    # URL present, no valid feed → method stays NULL.
    assert row["method"] is None


@pytest.mark.parametrize("placeholder", ["-", "–", "—", "N/A", "n/a", "none", ""])
def test_placeholder_feed_values_treated_as_blank(
    tmp_path: Path, database, placeholder: str
) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    name = f"Row {placeholder!r}"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        [name, "Ministry", "https://example.gov.bn/", placeholder],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["feed_supplied_count"] == 0
    row = database.query("SELECT * FROM sources WHERE name=?", [name])[0]
    assert row["feed_url"] is None
    assert "bad_feed" not in (row["flags"] or "")


def test_non_http_feed_gets_bad_feed_and_is_not_stored(
    tmp_path: Path, database
) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Bad Feed Source", "Ministry", "https://example.gov.bn/",
         "not-a-real-feed-url"],
    ])
    summary = registry.import_sources(csv_path, database)
    # Bad feeds still count as "supplied" so the user can see them.
    assert summary["feed_supplied_count"] == 1
    assert len(summary["bad_feed_details"]) == 1
    assert summary["bad_feed_details"][0]["value"] == "not-a-real-feed-url"

    row = database.query("SELECT * FROM sources WHERE name='Bad Feed Source'")[0]
    assert row["feed_url"] is None
    assert "bad_feed" in (row["flags"] or "")
    # URL present, invalid feed → method stays NULL (not "rss", not "manual").
    assert row["method"] is None
    assert "Feed value is not a valid http(s) URL" in (row["audit_notes"] or "")


def test_bad_feed_listed_in_report(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Bad A", "Ministry", "https://example.gov.bn/a", "ftp://example.gov.bn/x"],
        ["Bad B", "Ministry", "https://example.gov.bn/b", "just text"],
    ])
    summary = registry.import_sources(csv_path, database)
    report = summary["report"]
    assert "Rows with a Feed supplied: 2" in report
    assert "Rows with a bad feed (not stored):" in report
    assert "Bad A" in report
    assert "Bad B" in report


def test_report_shows_feed_supplied_count(tmp_path: Path, database) -> None:
    csv_path = tmp_path / "sources_raw.csv"
    _write_csv(csv_path, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Good Feed", "Ministry", "https://example.gov.bn/good",
         "https://example.gov.bn/good/feed.xml"],
        ["Bad Feed", "Ministry", "https://example.gov.bn/bad", "oops"],
        ["No Feed", "Ministry", "https://example.gov.bn/none", ""],
    ])
    summary = registry.import_sources(csv_path, database)
    assert summary["feed_supplied_count"] == 2
    report = summary["report"]
    assert "Rows with a Feed supplied: 2" in report
    # Empty-feed row should NOT be listed as bad.
    assert "No Feed (value:" not in report


def test_reimport_does_not_overwrite_existing_feed_url(
    tmp_path: Path, database
) -> None:
    """Hand-set feed_url wins even if the CSV now has a different Feed value."""
    csv_path_v1 = tmp_path / "sources_raw_v1.csv"
    _write_csv(csv_path_v1, [
        ["Source Name", "Type", "URL"],
        ["Hand Set Source", "Ministry", "https://example.gov.bn/"],
    ])
    registry.import_sources(csv_path_v1, database)
    sid = database.query(
        "SELECT * FROM sources WHERE name='Hand Set Source'"
    )[0]["source_id"]

    # Hand-set feed_url + method.
    database.update(
        "sources",
        {"source_id": sid},
        {"feed_url": "https://example.gov.bn/hand-set.xml", "method": "rss"},
    )

    # Now re-import a file where the Feed column offers a different URL.
    csv_path_v2 = tmp_path / "sources_raw_v2.csv"
    _write_csv(csv_path_v2, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Hand Set Source", "Ministry", "https://example.gov.bn/",
         "https://example.gov.bn/csv-value.xml"],
    ])
    registry.import_sources(csv_path_v2, database)

    row = database.get("sources", {"source_id": sid})
    assert row["feed_url"] == "https://example.gov.bn/hand-set.xml"
    assert row["method"] == "rss"


def test_reimport_does_not_overwrite_existing_method(
    tmp_path: Path, database
) -> None:
    """A hand-set method ('sitemap') is not flipped to 'rss' by a later Feed."""
    csv_path_v1 = tmp_path / "sources_raw_v1.csv"
    _write_csv(csv_path_v1, [
        ["Source Name", "Type", "URL"],
        ["Method Owner", "Ministry", "https://example.gov.bn/"],
    ])
    registry.import_sources(csv_path_v1, database)
    sid = database.query(
        "SELECT * FROM sources WHERE name='Method Owner'"
    )[0]["source_id"]

    database.update("sources", {"source_id": sid}, {"method": "sitemap"})

    csv_path_v2 = tmp_path / "sources_raw_v2.csv"
    _write_csv(csv_path_v2, [
        ["Source Name", "Type", "URL", "Feed"],
        ["Method Owner", "Ministry", "https://example.gov.bn/",
         "https://example.gov.bn/feed.xml"],
    ])
    registry.import_sources(csv_path_v2, database)

    row = database.get("sources", {"source_id": sid})
    # Method is hand-owned -> not flipped.
    assert row["method"] == "sitemap"
    # feed_url was NULL before, so it is filled by the CSV.
    assert row["feed_url"] == "https://example.gov.bn/feed.xml"