"""Unified backend facade consumed by the Streamlit frontend.

Keeps all Groq API calls, Whisper STT, Orpheus TTS, validation logic, and
SQLite database operations strictly separated from the frontend UI layer.
"""

from __future__ import annotations

from typing import Optional

from src.audio.groq_speech import GroqSpeechService
from src.config import Settings, get_settings
from src.db.repository import CandidateRepository
from src.domain.models import Candidate, CorrectionRecord, TurnOutput
from src.llm.groq_client import GroqLLMService
from src.services.conversation_engine import ConversationEngine


class AVABackendService:
    """Single backend boundary for the Streamlit UI."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.repo = CandidateRepository(self.settings.resolved_db_path())
        self.llm = GroqLLMService(self.settings)
        self.speech = GroqSpeechService(self.settings)
        self.engine = ConversationEngine(
            repository=self.repo,
            llm_service=self.llm,
            speech_service=self.speech,
            default_phone_region=self.settings.default_phone_region,
            max_history_turns=self.settings.max_history_turns,
        )

    @property
    def is_groq_configured(self) -> bool:
        """Whether a valid GROQ_API_KEY is available in backend configuration."""
        return self.settings.has_valid_groq_key

    def list_candidates(self) -> list[Candidate]:
        return self.repo.list_candidates()

    def get_correction_history(self, candidate_id: int) -> list[CorrectionRecord]:
        return self.repo.get_correction_history(candidate_id)

    def reset_candidate_demo(self, candidate_id: int, with_audio: bool = True) -> TurnOutput:
        self.repo.reset_candidate_demo(candidate_id)
        return self.engine.start_or_resume_session(
            candidate_id,
            force_new=True,
            synthesize_audio=with_audio,
        )

    def start_or_resume_session(self, candidate_id: int, with_audio: bool = True) -> TurnOutput:
        return self.engine.start_or_resume_session(
            candidate_id,
            force_new=False,
            synthesize_audio=with_audio,
        )

    def begin_verification(self, session_id: str, with_audio: bool = True) -> TurnOutput:
        return self.engine.begin_verification(session_id, synthesize_audio=with_audio)

    def process_text_turn(
        self,
        session_id: str,
        user_text: str,
        with_audio: bool = True,
    ) -> TurnOutput:
        return self.engine.handle_user_input(
            session_id,
            user_text,
            synthesize_audio=with_audio,
        )

    def process_voice_turn(
        self,
        session_id: str,
        audio_bytes: bytes,
        prompt_hint: str = "",
        with_audio: bool = True,
    ) -> tuple[str, Optional[TurnOutput], Optional[str]]:
        """Transcribe recorded audio via Groq Whisper, then advance conversation."""
        transcript, stt_error = self.speech.transcribe_audio(audio_bytes, prompt_hint=prompt_hint)
        if not transcript:
            return "", None, stt_error or "Could not understand the recording. Please try again or type your reply."
        turn_output = self.engine.handle_user_input(
            session_id,
            transcript,
            synthesize_audio=with_audio,
        )
        return transcript, turn_output, stt_error

    def confirm_pending(self, session_id: str, with_audio: bool = True) -> TurnOutput:
        return self.engine.confirm_all_pending(session_id, synthesize_audio=with_audio)

    def reject_pending(self, session_id: str, with_audio: bool = True) -> TurnOutput:
        return self.engine.reject_all_pending(session_id, synthesize_audio=with_audio)
