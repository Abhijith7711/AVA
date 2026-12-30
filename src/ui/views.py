"""Simple, readable Streamlit UI panels for AVA."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from src.domain.models import (
    FIELD_ORDER,
    Candidate,
    CorrectionRecord,
    FieldAssessment,
    FieldName,
    FieldStatus,
    TurnOutput,
)

_FRIENDLY_STATUS = {
    FieldStatus.VALID: "Verified",
    FieldStatus.MISSING: "Missing",
    FieldStatus.INVALID: "Invalid",
    FieldStatus.INCOMPLETE: "Incomplete",
    FieldStatus.NEEDS_CONFIRMATION: "Confirm",
}


def render_top_bar(turn_output: TurnOutput) -> None:
    """Render simple header with verification progress."""
    verified = turn_output.verified_count
    total = turn_output.total_fields
    header_html = (
        '<div class="ava-header">'
        '<div>'
        '<p class="ava-header-title">AVA &middot; HR Profile Check</p>'
        '<p class="ava-header-sub">Quick voice verification before your interview</p>'
        '</div>'
        f'<div class="ava-progress-pill">{verified} of {total} verified</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)
    st.progress(verified / total if total else 0.0)


def render_status_panel(
    candidate: Candidate,
    assessments: dict[FieldName, FieldAssessment],
    active_field: Optional[FieldName],
    history: list[CorrectionRecord],
) -> None:
    """Render clean single-line HTML status card (no leading spaces -> never shows raw code)."""
    rows: list[str] = []
    for field in FIELD_ORDER:
        assessment = assessments[field]
        raw_val = candidate.get_field_value(field)
        has_val = bool(raw_val and raw_val.strip())
        display_val = html.escape(raw_val) if has_val else "Not provided"
        empty_cls = " empty" if not has_val else ""
        active_cls = " is-active" if active_field == field else ""
        status_key = assessment.status.value
        friendly = _FRIENDLY_STATUS.get(assessment.status, status_key)
        note_html = (
            f'<div class="detail-note">{html.escape(assessment.reason)}</div>'
            if assessment.status != FieldStatus.VALID and assessment.reason
            else ""
        )
        rows.append(
            f'<div class="detail-row{active_cls}">'
            f'<div class="detail-top">'
            f'<span class="detail-label">{html.escape(field.label)}</span>'
            f'<span class="pill pill-{status_key}">{friendly}</span>'
            f'</div>'
            f'<div class="detail-val{empty_cls}">{display_val}</div>'
            f'{note_html}'
            f'</div>'
        )

    card_html = (
        '<div class="profile-card">'
        '<div class="profile-card-title">Your Details</div>'
        + "".join(rows)
        + '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    with st.expander(f"Saved Changes ({len(history)})", expanded=False):
        if not history:
            st.caption("No changes saved yet. AVA only updates a detail after you confirm.")
        else:
            for item in history:
                prev_txt = (item.previous_value or "(empty)").replace("`", "'")
                next_txt = (item.updated_value or "").replace("`", "'")
                outcome = "Saved" if item.confirmation_status.value == "CONFIRMED" else "Skipped"
                st.markdown(
                    f"**{item.field_name.label}** ({outcome})  \n"
                    f"`{prev_txt}` → `{next_txt}`"
                )
                st.divider()


def render_handoff_card(candidate: Candidate) -> None:
    """Render simple completion card with transition to HR interview."""
    safe_name = html.escape(candidate.full_name or "Candidate")
    handoff_html = (
        '<div class="handoff-box">'
        '<h3 style="margin:0 0 0.35rem 0;color:#6EE7B7;">All Set!</h3>'
        f'<p style="margin:0;color:#F1F5F9;font-size:0.95rem;">'
        f'Thank you, <strong>{safe_name}</strong>. Your details are verified and ready for your HR interview.'
        '</p>'
        '</div>'
    )
    st.markdown(handoff_html, unsafe_allow_html=True)

    if st.button("Start HR Interview", type="primary", use_container_width=True):
        st.session_state["interview_started"] = True

    if st.session_state.get("interview_started"):
        st.success("Great! You are now connected to your HR interview.")


def render_recent_dialogue_drawer(turn_output: TurnOutput) -> None:
    """Simple collapsed conversation history drawer."""
    with st.expander("Conversation History", expanded=False):
        for turn in turn_output.recent_turns:
            speaker = "AVA" if turn.speaker == "AVA" else "You"
            st.markdown(f"**{speaker}:** {turn.message}")
