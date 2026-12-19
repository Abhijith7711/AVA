"""Bidirectional Streamlit component for AVA avatar, Groq TTS playback, and hands-free VAD mic."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Optional

import streamlit.components.v1 as components

from src.domain.models import AvatarState, ConversationState

_COMPONENT_DIR = Path(__file__).resolve().parent
_ava_voice_component = components.declare_component(
    "ava_voice_stage",
    path=str(_COMPONENT_DIR),
)


def render_ava_voice_stage(
    ava_message: str,
    avatar_state: AvatarState,
    conversation_state: ConversationState,
    audio_bytes: Optional[bytes] = None,
    audio_mime: str = "audio/wav",
    active_field_label: Optional[str] = None,
    pending_summary: Optional[str] = None,
    turn_key: str = "init",
    key: str = "ava_voice_stage",
) -> Optional[dict[str, Any]]:
    """Render AVA visual character with Groq TTS audio and hands-free VAD microphone."""
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii") if audio_bytes else ""
    return _ava_voice_component(
        ava_message=ava_message,
        avatar_state=avatar_state.value,
        conversation_state=conversation_state.value,
        audio_b64=audio_b64,
        audio_mime=audio_mime,
        active_field_label=active_field_label or "",
        pending_summary=pending_summary or "",
        turn_key=turn_key,
        key=key,
        default=None,
    )
