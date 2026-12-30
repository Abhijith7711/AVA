"""Scenario & integration tests for AI-driven Groq conversation, multi-field updates & SQLite."""

import tempfile
import unittest
from pathlib import Path
from typing import Optional

from src.config import Settings
from src.db.repository import CandidateRepository
from src.domain.models import (
    AvatarState,
    ConfirmationAction,
    ConfirmationStatus,
    ConversationState,
    ExtractedFieldUpdate,
    FieldName,
    FieldSemanticReview,
    FieldStatus,
    GroqTurnDecision,
    VerificationStatus,
)
from src.llm.groq_client import GroqLLMService
from src.services.conversation_engine import ConversationEngine


class FakeGroqSpeechService:
    """Deterministic speech stub returning fake WAV bytes."""

    def transcribe_audio(self, audio_bytes: bytes, prompt_hint: str = "") -> tuple[str, Optional[str]]:
        return "My email is rahul.kumar@gmail.com", None

    def synthesize_speech(self, text: str) -> tuple[Optional[bytes], Optional[str]]:
        return b"RIFF_FAKE_WAV", None


class FakeGroqLLMService:
    """Scripted Groq LLM double simulating dynamic multi-field reasoning."""

    def __init__(self) -> None:
        self.scripted: dict[str, GroqTurnDecision] = {}

    @property
    def mode_label(self) -> str:
        return "Groq (test-double)"

    def is_configured(self) -> bool:
        return True

    def generate_reply(self, situation: str, fallback_text: str) -> tuple[str, Optional[str]]:
        return f"AI: {situation}", None

    def reason_turn(
        self,
        state,
        candidate,
        assessments,
        active_field,
        pending_proposals,
        recent_turns,
        user_message: str,
    ) -> tuple[Optional[GroqTurnDecision], Optional[str]]:
        if user_message in self.scripted:
            return self.scripted[user_message], None
        return (
            GroqTurnDecision(
                intent="clarify_or_unclear",
                ava_reply="Could you please clarify that detail?",
            ),
            None,
        )


class TestGroqConversationScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = CandidateRepository(Path(self._tmp.name) / "e2e_groq.db")
        self.llm = FakeGroqLLMService()
        self.speech = FakeGroqSpeechService()
        self.engine = ConversationEngine(
            repository=self.repo,
            llm_service=self.llm,
            speech_service=self.speech,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _insert_valid_candidate(self) -> int:
        from src.db.schema import utc_now_iso

        with self.repo._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO candidates (
                    full_name, email, phone, address,
                    needs_reconfirm, verification_status, updated_at
                )
                VALUES (?, ?, ?, ?, 0, 'PENDING', ?)
                """,
                (
                    "Ananya",
                    "ananya@gmail.com",
                    "+91 9847012345",
                    "Flat 4B, Skyline Apartments, MG Road, Kochi, Kerala 682016",
                    utc_now_iso(),
                ),
            )
            conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def test_all_valid_candidate_completes_without_unnecessary_questions(self) -> None:
        cid = self._insert_valid_candidate()
        out = self.engine.start_or_resume_session(cid)
        self.assertEqual(out.session.current_state, ConversationState.GREETING)
        self.assertEqual(out.audio_bytes, b"RIFF_FAKE_WAV")

        out = self.engine.begin_verification(out.session.session_id)
        self.assertEqual(out.session.current_state, ConversationState.HANDOFF)
        self.assertEqual(out.avatar_state, AvatarState.COMPLETED)
        self.assertEqual(self.repo.get_candidate(cid).verification_status, VerificationStatus.VERIFIED)

    def test_multi_field_extraction_confirmation_rejection_and_completion(self) -> None:
        out = self.engine.start_or_resume_session(1)
        sid = out.session.session_id
        out = self.engine.begin_verification(sid)
        self.assertEqual(out.session.active_field, FieldName.EMAIL)

        # 1. Candidate gives BOTH email and phone in a single natural sentence!
        multi_msg = "My email is rahul.kumar@gmail.com and my phone is 9876543210"
        self.llm.scripted[multi_msg] = GroqTurnDecision(
            intent="provide_info",
            extracted_updates=[
                ExtractedFieldUpdate(field="email", value="rahul.kumar@gmail.com"),
                ExtractedFieldUpdate(field="phone", value="9876543210"),
            ],
            next_focus_field="address",
            ava_reply="Got both your email and phone!",
        )
        out = self.engine.handle_user_input(sid, multi_msg)
        self.assertEqual(out.session.current_state, ConversationState.AWAITING_CONFIRMATION)
        self.assertEqual(len(out.session.pending_proposals), 2)
        # DB MUST NOT be modified before explicit confirmation
        self.assertEqual(self.repo.get_candidate(1).email, "hiii")
        self.assertEqual(self.repo.get_candidate(1).phone, "98765432101")

        # 2. Candidate confirms email but rejects phone (mixed confirmation + rejection!)
        mixed_msg = "Save the email, but the phone is wrong"
        self.llm.scripted[mixed_msg] = GroqTurnDecision(
            intent="mixed_update_and_confirm",
            confirmations=[
                ConfirmationAction(field="email", decision="confirm"),
                ConfirmationAction(field="phone", decision="reject"),
            ],
            next_focus_field="phone",
            ava_reply="Okay, I'll save email only.",
        )
        out = self.engine.handle_user_input(sid, mixed_msg)
        self.assertEqual(self.repo.get_candidate(1).email, "rahul.kumar@gmail.com")
        self.assertEqual(self.repo.get_candidate(1).phone, "98765432101")
        self.assertEqual(out.session.pending_proposals, [])

        # Audit history recorded both CONFIRMED email and REJECTED phone!
        history = self.repo.get_correction_history(1)
        self.assertEqual(len(history), 2)
        statuses = {h.field_name: h.confirmation_status for h in history}
        self.assertEqual(statuses[FieldName.EMAIL], ConfirmationStatus.CONFIRMED)
        self.assertEqual(statuses[FieldName.PHONE], ConfirmationStatus.REJECTED)

        # 3. Invalid phone rejected deterministically by phonenumbers even if LLM extracts it
        bad_phone_msg = "Try 12345"
        self.llm.scripted[bad_phone_msg] = GroqTurnDecision(
            intent="provide_info",
            extracted_updates=[ExtractedFieldUpdate(field="phone", value="12345")],
            ava_reply="Checking phone.",
        )
        out = self.engine.handle_user_input(sid, bad_phone_msg)
        self.assertEqual(out.session.pending_proposals, [])
        self.assertEqual(out.session.current_state, ConversationState.AWAITING_CANDIDATE_RESPONSE)

        # 4. Candidate gives valid phone AND full address in one final turn, then confirms via UI button
        final_msg = "Phone is 9876543210 and address is Flat 12B, Marine Drive, Kochi, Kerala 682031"
        self.llm.scripted[final_msg] = GroqTurnDecision(
            intent="provide_info",
            extracted_updates=[
                ExtractedFieldUpdate(field="phone", value="9876543210"),
                ExtractedFieldUpdate(field="address", value="Flat 12B, Marine Drive, Kochi, Kerala 682031"),
            ],
            ava_reply="Please confirm both.",
        )
        out = self.engine.handle_user_input(sid, final_msg)
        self.assertEqual(len(out.session.pending_proposals), 2)

        out = self.engine.confirm_all_pending(sid)
        self.assertEqual(out.session.current_state, ConversationState.HANDOFF)
        self.assertEqual(out.avatar_state, AvatarState.COMPLETED)
        self.assertEqual(out.verified_count, 4)
        self.assertEqual(self.repo.get_candidate(1).phone, "+91 98765 43210")
        self.assertEqual(self.repo.get_candidate(1).verification_status, VerificationStatus.VERIFIED)

    def test_ai_semantic_review_flags_stale_field_even_if_technically_valid(self) -> None:
        cid = self._insert_valid_candidate()
        out = self.engine.start_or_resume_session(cid)
        sid = out.session.session_id
        # Simulate candidate interrupting greeting to say address is outdated
        stale_msg = "Wait, that Kochi address is my old home."
        self.llm.scripted[stale_msg] = GroqTurnDecision(
            intent="provide_info",
            semantic_reviews=[
                FieldSemanticReview(
                    field="address",
                    assessment="incomplete",
                    note="Candidate stated stored address is outdated.",
                )
            ],
            next_focus_field="address",
            ava_reply="Thanks for telling me! What is your current residential address?",
        )
        out = self.engine.handle_user_input(sid, stale_msg)
        self.assertEqual(out.session.current_state, ConversationState.AWAITING_CANDIDATE_RESPONSE)
        self.assertEqual(out.session.field_assessments[FieldName.ADDRESS].status, FieldStatus.INCOMPLETE)
        self.assertEqual(out.session.active_field, FieldName.ADDRESS)

    def test_missing_groq_api_key_handled_gracefully(self) -> None:
        settings = Settings(groq_api_key=None)
        llm = GroqLLMService(settings)
        engine = ConversationEngine(repository=self.repo, llm_service=llm)
        out = engine.start_or_resume_session(1, force_new=True, synthesize_audio=False)
        self.assertIsNotNone(out.api_error)
        out2 = engine.handle_user_input(out.session.session_id, "My email is rahul@gmail.com", synthesize_audio=False)
        self.assertIsNotNone(out2.api_error)
        self.assertEqual(self.repo.get_candidate(1).email, "hiii")

    def test_reasoning_model_uses_low_effort_and_high_token_budget(self) -> None:
        from unittest.mock import MagicMock

        settings = Settings(groq_api_key="gsk_test", groq_llm_model="openai/gpt-oss-120b")
        llm = GroqLLMService(settings)
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content='{"ava_reply":"Hi Rahul!"}'))]
        )
        llm._client = mock_client

        raw = llm._chat_json([{"role": "user", "content": "hi"}], temperature=0.3, max_tokens=160)
        self.assertEqual(raw, '{"ava_reply":"Hi Rahul!"}')
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["reasoning_effort"], "low")
        self.assertGreaterEqual(call_kwargs["max_completion_tokens"], 1200)


if __name__ == "__main__":
    unittest.main()
