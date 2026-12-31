"""Streamlit frontend entrypoint for AVA — Simple Voice HR Verification Assistant.

Strictly UI-only: all Groq AI calls, Whisper STT, Orpheus TTS, validation,
and SQLite persistence live behind AVABackendService.
"""

from __future__ import annotations

import base64
import html

import streamlit as st

from src.backend.service import AVABackendService
from src.domain.models import ConversationState, TurnOutput
from src.ui.ava_voice_component import render_ava_voice_stage
from src.ui.styles import inject_global_styles
from src.ui.views import (
    render_handoff_card,
    render_recent_dialogue_drawer,
    render_status_panel,
    render_top_bar,
)

st.set_page_config(
    page_title="AVA · HR Profile Check",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading AVA...")
def get_backend() -> AVABackendService:
    """Initialize backend service once across Streamlit reruns."""
    return AVABackendService()


def _clear_ui_session_keys() -> None:
    for key in ("turn_output", "interview_started", "last_voice_transcript", "last_voice_event_id"):
        st.session_state.pop(key, None)


def _format_pending_summary(turn_output: TurnOutput) -> str | None:
    proposals = turn_output.session.pending_proposals
    if proposals:
        return ", ".join(f"{p.field.label}: {p.proposed_value}" for p in proposals)
    if turn_output.session.pending_field and turn_output.session.pending_value:
        return f"{turn_output.session.pending_field.label}: {turn_output.session.pending_value}"
    return None


def main() -> None:
    inject_global_styles()
    backend = get_backend()

    if not backend.is_groq_configured:
        st.warning(
            "Configure `GROQ_API_KEY` in Streamlit Secrets or your local `.env` "
            "to enable AVA's voice and AI conversation."
        )

    candidates = backend.list_candidates()
    if not candidates:
        st.error("No candidate profiles found.")
        return

    candidate_map = {c.candidate_id: c for c in candidates}
    if (
        "selected_candidate_id" not in st.session_state
        or st.session_state["selected_candidate_id"] not in candidate_map
    ):
        st.session_state["selected_candidate_id"] = candidates[0].candidate_id

    # Compact header + candidate picker + reset
    header_placeholder = st.empty()
    ctrl_left, ctrl_right = st.columns([3.5, 1.0])
    with ctrl_left:
        selected_id = st.selectbox(
            "Candidate",
            options=[c.candidate_id for c in candidates],
            index=[c.candidate_id for c in candidates].index(st.session_state["selected_candidate_id"]),
            format_func=lambda cid: f"{candidate_map[cid].full_name or 'Candidate'}",
            label_visibility="collapsed",
        )
    with ctrl_right:
        reset_clicked = st.button("Reset", use_container_width=True)

    if selected_id != st.session_state["selected_candidate_id"]:
        st.session_state["selected_candidate_id"] = selected_id
        _clear_ui_session_keys()
        st.rerun()

    if reset_clicked:
        _clear_ui_session_keys()
        st.session_state["turn_output"] = backend.reset_candidate_demo(selected_id)
        st.rerun()

    if "turn_output" not in st.session_state:
        st.session_state["turn_output"] = backend.start_or_resume_session(selected_id)

    turn_output: TurnOutput = st.session_state["turn_output"]
    session = turn_output.session
    candidate = turn_output.candidate
    state = session.current_state

    with header_placeholder:
        render_top_bar(turn_output)

    if turn_output.api_error:
        st.error(turn_output.api_error)
    if turn_output.tts_error:
        st.caption(turn_output.tts_error)

    col_stage, col_status = st.columns([1.8, 1.0], gap="large")

    with col_stage:
        active_label = session.active_field.label if session.active_field else None
        pending_summary = _format_pending_summary(turn_output)
        turn_key = f"{session.session_id}:{len(turn_output.recent_turns)}:{turn_output.avatar_state.value}"

        voice_event = render_ava_voice_stage(
            ava_message=turn_output.ava_message,
            avatar_state=turn_output.avatar_state,
            conversation_state=state,
            audio_bytes=turn_output.audio_bytes,
            audio_mime=turn_output.audio_mime,
            active_field_label=active_label,
            pending_summary=pending_summary,
            turn_key=turn_key,
            key=f"ava_voice_stage_{session.session_id}",
        )

        # Handle hands-free mic events from AVA
        if isinstance(voice_event, dict) and voice_event.get("id"):
            event_id = voice_event["id"]
            if event_id != st.session_state.get("last_voice_event_id"):
                st.session_state["last_voice_event_id"] = event_id
                action = voice_event.get("action")

                if action == "start_verification":
                    with st.spinner("Starting check..."):
                        st.session_state["turn_output"] = backend.begin_verification(session.session_id)
                    st.rerun()

                elif action == "voice_audio" and voice_event.get("audio_b64"):
                    try:
                        audio_bytes = base64.b64decode(voice_event["audio_b64"], validate=True)
                    except (ValueError, TypeError):
                        st.warning("Received invalid audio data. Please try speaking again.")
                        audio_bytes = b""
                    if audio_bytes:
                        first_name = (candidate.full_name or "").split(" ")[0]
                        hint = (
                            f"{first_name}, {active_label}. " if (first_name and active_label) else f"{active_label}. " if active_label else ""
                        ) + "Name, email, phone number, residential address, yes or no."
                        with st.spinner("Listening & thinking..."):
                            transcript, voice_turn, stt_err = backend.process_voice_turn(
                                session_id=session.session_id,
                                audio_bytes=audio_bytes,
                                prompt_hint=hint,
                            )
                        if voice_turn is not None:
                            st.session_state["last_voice_transcript"] = transcript
                            st.session_state["turn_output"] = voice_turn
                            st.rerun()
                        else:
                            st.warning(stt_err or "I couldn't hear that clearly. Please try again.")

        # Simple contextual actions
        if state == ConversationState.GREETING:
            btn_label = (
                "Start Check"
                if turn_output.question_queue
                else "Proceed to Interview"
            )
            if st.button(btn_label, type="primary", use_container_width=True):
                with st.spinner("Starting..."):
                    st.session_state["turn_output"] = backend.begin_verification(session.session_id)
                st.rerun()

        elif state == ConversationState.AWAITING_CONFIRMATION:
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Yes, Save", type="primary", use_container_width=True):
                    with st.spinner("Saving..."):
                        st.session_state["turn_output"] = backend.confirm_pending(session.session_id)
                    st.rerun()
            with c2:
                if st.button("No, Change It", use_container_width=True):
                    with st.spinner("Okay..."):
                        st.session_state["turn_output"] = backend.reject_pending(session.session_id)
                    st.rerun()

        elif state in (ConversationState.VERIFICATION_COMPLETE, ConversationState.HANDOFF):
            render_handoff_card(candidate)

        # Clean fallback text reply box
        if state != ConversationState.GREETING:
            last_heard = st.session_state.get("last_voice_transcript")
            if last_heard:
                st.markdown(
                    f'<div class="heard-chip">You said: “{html.escape(last_heard)}”</div>',
                    unsafe_allow_html=True,
                )

            placeholder = (
                "Or type Yes / No, or a correction..."
                if state == ConversationState.AWAITING_CONFIRMATION
                else "Or type your reply here..."
            )
            with st.form("ava_response_form", clear_on_submit=True):
                in_col, send_col = st.columns([4.5, 1.0])
                with in_col:
                    user_text = st.text_input(
                        "Reply",
                        placeholder=placeholder,
                        label_visibility="collapsed",
                    )
                with send_col:
                    submitted = st.form_submit_button("Send", type="primary", use_container_width=True)

            if submitted and user_text.strip():
                st.session_state.pop("last_voice_transcript", None)
                with st.spinner("Thinking..."):
                    st.session_state["turn_output"] = backend.process_text_turn(
                        session.session_id,
                        user_text.strip(),
                    )
                st.rerun()

        render_recent_dialogue_drawer(turn_output)

    with col_status:
        history = backend.get_correction_history(candidate.candidate_id)
        render_status_panel(
            candidate=candidate,
            assessments=session.field_assessments,
            active_field=session.active_field,
            history=history,
        )


if __name__ == "__main__":
    main()
