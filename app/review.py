"""Codex Scout review app: Queue and Review pages (Step 2).

Calls app.helpers, scout.events and Database methods only.
No SQL, no network, localhost only.
"""
from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from app.db import Database
from app.helpers import (
    check_date_input,
    get_audit_log,
    get_event_detail,
    list_events_for_queue,
    load_vocab_options,
    rule_labels,
)
from scout.events import approve_event, reject_event, update_event_fields

REJECT_REASONS = [
    "not_adopted",
    "outside_date_window",
    "fails_criteria",
    "duplicate",
    "not_national",
    "other",
]
TEXT_PREVIEW_CHARS = 3000
LOCKED_STATUSES = {"approved", "rejected", "exported"}
DATE_FIELDS = ("adoption_date", "implementation_date")

DROPDOWN_FIELDS = (
    ("country", "country"),
    ("region", "region"),
    ("editorial_pillar", "editorial_pillar"),
    ("domain", "domain"),
    ("instrument_type", "instrument_type"),
)
MULTISELECT_FIELDS = (("affected_sectors", "affected_sector"),)
TEXT_FIELDS = (
    "policy_title",
    "short_title",
    "organization",
    "keywords",
    "official_source_url",
    "adoption_date",
    "implementation_date",
    "override_reason",
    "reviewer_notes",
)
TEXTAREA_FIELDS = ("executive_summary",)


def _norm(value) -> str:
    return "" if value is None else str(value).strip()


def _split_sectors(raw) -> list[str]:
    text = _norm(raw)
    if not text:
        return []
    return [part for part in re.split(r"\s*[\n|;,]\s*", text) if part]


def _short(text, limit: int = 70) -> str:
    s = _norm(text)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _pick(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return ""


def _label(field: str) -> str:
    return field.replace("_", " ").capitalize()


def main() -> None:
    st.set_page_config(page_title="Codex Scout Review", layout="wide")
    with Database() as db:
        if st.session_state.get("_go_review"):
            st.session_state.page_nav = "Review"
            st.session_state["_go_review"] = False
        page = st.sidebar.radio("Page", ["Queue", "Review"], key="page_nav")
        st.sidebar.caption("Reviewer: Matthew")
        if page == "Queue":
            render_queue(db)
        else:
            render_review(db)


def render_queue(db) -> None:
    st.title("Queue")
    all_rows = db.list_events_with_source()

    counts: dict[str, int] = {}
    for row in all_rows:
        status = _norm(row.get("status")) or "(unknown)"
        counts[status] = counts.get(status, 0) + 1
    if counts:
        cols = st.columns(len(counts))
        for col, (status, count) in zip(cols, sorted(counts.items())):
            col.metric(status, count)
    else:
        st.info("No events in the database yet.")

    vocab = load_vocab_options()
    statuses = sorted(counts)
    default_statuses = [s for s in ("pending", "needs_official_source") if s in statuses]
    if not default_statuses:
        default_statuses = statuses

    countries = sorted(
        {_norm(r.get("country")) for r in all_rows if _norm(r.get("country"))}
        | set(vocab.get("country") or [])
    )
    pillars = sorted(
        {_norm(r.get("editorial_pillar")) for r in all_rows if _norm(r.get("editorial_pillar"))}
        | set(vocab.get("editorial_pillar") or [])
    )
    confidences = sorted(
        {_norm(r.get("confidence")) for r in all_rows if _norm(r.get("confidence"))}
    )
    tiers = sorted(
        {_norm(r.get("source_tier")) for r in all_rows if _norm(r.get("source_tier"))}
    )

    f_status = st.multiselect("Status", statuses, default=default_statuses, key="f_status")
    f_country = st.selectbox("Country", ["All"] + countries, key="f_country")
    f_pillar = st.selectbox("Pillar", ["All"] + pillars, key="f_pillar")
    f_confidence = st.selectbox("Confidence", ["All"] + confidences, key="f_confidence")
    f_tier = st.selectbox("Source tier", ["All"] + tiers, key="f_tier")

    filters = {
        "status": tuple(f_status),
        "country": None if f_country == "All" else f_country,
        "pillar": None if f_pillar == "All" else f_pillar,
        "confidence": None if f_confidence == "All" else f_confidence,
        "source_tier": None if f_tier == "All" else f_tier,
    }
    rows = list_events_for_queue(db, filters)

    if not rows:
        st.info("No events match these filters.")
        return

    st.dataframe(
        [
            {
                "id": r.get("event_id"),
                "title": _short(r.get("title"), 70),
                "country": _norm(r.get("country")),
                "pillar": _norm(r.get("editorial_pillar")),
                "status": _norm(r.get("status")),
                "confidence": _norm(r.get("confidence")),
                "blocking": ", ".join(r.get("blocking_codes") or []),
            }
            for r in rows
        ],
        use_container_width=True,
        hide_index=True,
    )

    by_id = {r["event_id"]: r for r in rows}
    picked = st.selectbox(
        "Pick an event",
        list(by_id),
        format_func=lambda eid: f"{eid} — {_short(by_id[eid].get('title'), 60)}",
        key="pick_event",
    )
    if st.button("Open in Review"):
        st.session_state.selected_event_id = picked
        st.session_state["_go_review"] = True
        st.rerun()


def render_review(db) -> None:
    st.title("Review")
    event_id = st.session_state.get("selected_event_id")
    if not event_id:
        st.info("Choose an event on the Queue page, then click 'Open in Review'.")
        return
    detail = get_event_detail(db, event_id)
    if detail is None:
        st.error(f"Event {event_id} was not found.")
        return

    event = detail["event"]
    validation = detail["validation"]
    status = _norm(event.get("status"))
    locked = status in LOCKED_STATUSES

    st.subheader(f"Event {event_id}: {_short(event.get('title'), 80)}")
    if locked:
        st.warning(f"This event is {status}. Edits are disabled.")
    else:
        st.caption(f"Status: {status or '(unknown)'}")

    left, right = st.columns(2)
    with left:
        changes = _render_editable(event, event_id, locked)
    with right:
        _render_readonly(detail)

    _render_validation(validation)
    _render_actions(db, event_id, detail, changes, locked)
    _render_audit(db, event_id)


def _render_editable(event, event_id, locked):
    st.markdown("#### Edit fields")
    vocab = load_vocab_options()
    changes = {}

    for field, vkey in DROPDOWN_FIELDS:
        opts = [""] + list(vocab.get(vkey) or [])
        current = _norm(event.get(field))
        if current and current not in opts:
            opts.append(current)
        index = opts.index(current) if current in opts else 0
        value = st.selectbox(
            _label(field), opts, index=index,
            key=f"edit_{event_id}_{field}", disabled=locked,
        )
        if value != current:
            changes[field] = value

    for field, vkey in MULTISELECT_FIELDS:
        opts = list(vocab.get(vkey) or [])
        current_list = _split_sectors(event.get(field))
        for item in current_list:
            if item not in opts:
                opts.append(item)
        value = st.multiselect(
            _label(field), opts, default=current_list,
            key=f"edit_{event_id}_{field}", disabled=locked,
        )
        if list(value) != current_list:
            changes[field] = list(value)

    for field in TEXT_FIELDS:
        current = _norm(event.get(field))
        value = st.text_input(
            _label(field), value=current,
            key=f"edit_{event_id}_{field}", disabled=locked,
        )
        if _norm(value) != current:
            changes[field] = value

    for field in TEXTAREA_FIELDS:
        current = _norm(event.get(field))
        value = st.text_area(
            _label(field), value=current, height=140,
            key=f"edit_{event_id}_{field}", disabled=locked,
        )
        if _norm(value) != current:
            changes[field] = value

    current_bool = bool(event.get("corroborated"))
    value_bool = st.checkbox(
        "Corroborated", value=current_bool,
        key=f"edit_{event_id}_corroborated", disabled=locked,
    )
    if bool(value_bool) != current_bool:
        changes["corroborated"] = bool(value_bool)

    return changes


def _render_readonly(detail) -> None:
    st.markdown("#### Source & evidence")
    st.write(f"**Source:** {_norm(detail.get('source_name')) or '(none)'}")
    st.write(f"**Tier:** {_norm(detail.get('source_tier')) or '(none)'}")
    url = _norm(detail.get("source_url"))
    if url:
        st.markdown(f"[Open source]({url})")
    else:
        st.caption("No official source URL recorded.")

    st.markdown("**Fetched text (first ~3000 characters)**")
    path = _norm(detail.get("text_path"))
    if not path:
        st.caption("No fetched text path recorded for this event.")
    else:
        p = Path(path)
        if not p.exists():
            st.caption("The fetched text file is missing on disk.")
        else:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[:TEXT_PREVIEW_CHARS]
                st.text_area(
                    "Fetched text", value=text, height=260,
                    disabled=True, key=f"fetched_{path}",
                )
            except OSError:
                st.caption("The fetched text file could not be read.")

    st.markdown("**Adoption evidence**")
    st.write(_norm(detail.get("adoption_evidence")) or "(none)")

    st.markdown("**Original-language title**")
    st.write(_norm(detail.get("original_language_title")) or "(none)")

    st.markdown("**Pass 1 rationale**")
    st.write(_norm(detail.get("pass1_rationale")) or "(none)")


def _render_validation(validation) -> None:
    labels = rule_labels()
    st.markdown("#### Validation")
    if validation.get("blocked"):
        st.error("BLOCKED — this event cannot be approved yet.")
    else:
        st.success("NOT BLOCKED — this event can be approved.")
    st.write(f"**Confidence:** {_norm(validation.get('confidence')) or '(none)'}")

    hard = validation.get("hard_failures") or []
    soft = validation.get("soft_flags") or []
    if hard:
        st.markdown("**Hard failures**")
        for flag in hard:
            code = _norm(flag.get("code"))
            st.write(f"- `{code}` — {labels.get(code, '')}")
    if soft:
        st.markdown("**Soft flags**")
        for flag in soft:
            code = _norm(flag.get("code"))
            st.write(f"- `{code}` — {labels.get(code, '')}")
    if not hard and not soft:
        st.caption("No hard failures or soft flags.")


def _render_actions(db, event_id, detail, changes, locked) -> None:
    st.markdown("#### Actions")
    if locked:
        return

    save_col, approve_col = st.columns(2)
    with save_col:
        if st.button("Save changes", disabled=not changes):
            problems = []
            for field in DATE_FIELDS:
                if field in changes:
                    ok, message = check_date_input(changes[field])
                    if not ok:
                        problems.append(f"{_label(field)}: {message}")
            if problems:
                for problem in problems:
                    st.error(problem)
            else:
                try:
                    update_event_fields(db, event_id, changes, who="reviewer")
                    st.rerun()
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
        if not changes:
            st.caption("No changes to save.")

    with approve_col:
        blocked = bool(detail["validation"].get("blocked"))
        if st.button("Approve", disabled=blocked):
            try:
                approve_event(db, event_id)
                st.rerun()
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
        if blocked:
            st.caption("Approve is disabled while the event is blocked.")

    st.markdown("**Reject**")
    reason = st.selectbox("Reason code", REJECT_REASONS, key=f"reject_reason_{event_id}")
    notes = st.text_area("Reject notes", key=f"reject_notes_{event_id}", height=80)
    if st.button("Reject"):
        try:
            reject_event(db, event_id, reason, notes)
            st.rerun()
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _render_audit(db, event_id) -> None:
    with st.expander("Audit log"):
        entries = get_audit_log(db, event_id) or []
        if not entries:
            st.caption("No audit entries yet.")
            return
        for entry in entries:
            field = _pick(entry, "field", "field_name")
            old = _pick(entry, "old_value", "old")
            new = _pick(entry, "new_value", "new")
            when = _pick(entry, "changed_at", "when", "created_at", "timestamp")
            by = _pick(entry, "changed_by", "by", "who")
            st.write(f"- **{field}**: `{old}` → `{new}`  \n  {when} by {by}")


if __name__ == "__main__":
    main()
