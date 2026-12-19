"""AI-driven dynamic conversation engine with deterministic validation & confirmation gating."""

from __future__ import annotations

import uuid
from typing import Optional

from src.audio.groq_speech import SpeechServiceProtocol
from src.db.repository import CandidateRepository
from src.db.schema import utc_now_iso
from src.domain.models import (
    FIELD_ORDER,
    AvatarState,
    Candidate,
    ConversationState,
    ConversationTurn,
    FieldAssessment,
    FieldName,
    FieldStatus,
    GroqTurnDecision,
    PendingProposal,
    TurnOutput,
    VerificationSession,
    VerificationStatus,
)
from src.domain.planner import build_question_queue, count_verified_fields, get_next_field
from src.domain.validators import validate_field, validate_profile
from src.llm.groq_client import LLMServiceProtocol


class ConversationEngine:
    """Orchestrates Groq LLM reasoning, validation, SQLite audit logs, and Groq TTS."""

    def __init__(
        self,
        repository: CandidateRepository,
        llm_service: LLMServiceProtocol,
        speech_service: Optional[SpeechServiceProtocol] = None,
        default_phone_region: str = "IN",
        max_history_turns: int = 8,
    ) -> None:
        self.repo = repository
        self.llm = llm_service
        self.speech = speech_service
        self.default_phone_region = default_phone_region
        self.max_history_turns = max_history_turns

    def start_or_resume_session(
        self,
        candidate_id: int,
        force_new: bool = False,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Load latest session or create a fresh GREETING session with dynamic AI intro."""
        candidate = self.repo.get_candidate(candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate {candidate_id} does not exist.")

        if not force_new:
            existing = self.repo.get_latest_session_for_candidate(candidate_id)
            if existing is not None:
                turns = self.repo.get_turns(existing.session_id)
                last_ava = next(
                    (t.message for t in reversed(turns) if t.speaker == "AVA"),
                    self._fallback_greeting(candidate, existing.field_assessments),
                )
                return self._finalize_turn_output(
                    session=existing,
                    candidate=candidate,
                    ava_message=last_ava,
                    avatar_state=self._avatar_for_state(existing.current_state),
                    turns=turns,
                    synthesize_audio=synthesize_audio,
                )

        assessments = validate_profile(candidate, default_region=self.default_phone_region)
        now = utc_now_iso()
        session = VerificationSession(
            session_id=uuid.uuid4().hex[:12],
            candidate_id=candidate.candidate_id,
            current_state=ConversationState.GREETING,
            active_field=None,
            pending_field=None,
            pending_value=None,
            pending_proposals=[],
            field_assessments=assessments,
            started_at=now,
            updated_at=now,
        )
        self.repo.save_session(session)
        if candidate.verification_status == VerificationStatus.PENDING:
            self.repo.update_verification_status(candidate_id, VerificationStatus.IN_PROGRESS)
            candidate = self.repo.get_candidate(candidate_id) or candidate

        fallback_greeting = self._fallback_greeting(candidate, assessments)
        greeting_msg, api_error = self.llm.generate_greeting(
            candidate=candidate,
            assessments=assessments,
            fallback_text=fallback_greeting,
        )
        return self._record_ava_turn(
            session=session,
            candidate=candidate,
            ava_message=greeting_msg,
            avatar_state=AvatarState.SPEAKING,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    def begin_verification(
        self,
        session_id: str,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Transition from GREETING into dynamic verification or immediate completion."""
        session, candidate = self._load_session_and_candidate(session_id)
        queue = build_question_queue(session.field_assessments)

        if not queue:
            return self._complete_verification(
                session=session,
                candidate=candidate,
                just_saved_fields=[],
                synthesize_audio=synthesize_audio,
            )

        next_field = queue[0]
        session.current_state = ConversationState.AWAITING_CANDIDATE_RESPONSE
        session.active_field = next_field
        session.updated_at = utc_now_iso()
        self.repo.save_session(session)

        fallback_q = self._fallback_question(session.field_assessments[next_field])
        question, api_error = self.llm.phrase_outcome(
            candidate=candidate,
            assessments=session.field_assessments,
            pending_proposals=session.pending_proposals,
            just_saved_fields=[],
            just_rejected_fields=[],
            validation_errors=[],
            next_focus_field=next_field,
            is_complete=False,
            fallback_text=fallback_q,
        )
        return self._record_ava_turn(
            session=session,
            candidate=candidate,
            ava_message=question,
            avatar_state=AvatarState.SPEAKING,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    def handle_user_input(
        self,
        session_id: str,
        user_text: str,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Process candidate speech/text dynamically using Groq LLM + deterministic validation."""
        cleaned_input = user_text.strip()
        session, candidate = self._load_session_and_candidate(session_id)

        if not cleaned_input:
            turns = self.repo.get_turns(session.session_id)
            return self._finalize_turn_output(
                session=session,
                candidate=candidate,
                ava_message="I didn't receive a message. Please speak or type your response whenever you're ready.",
                avatar_state=AvatarState.LISTENING,
                turns=turns,
                synthesize_audio=False,
            )

        self.repo.append_turn(
            ConversationTurn(
                session_id=session.session_id,
                speaker="CANDIDATE",
                message=cleaned_input,
                state_after=session.current_state,
            )
        )
        recent_turns = self.repo.get_turns(session.session_id, limit=self.max_history_turns)

        decision, api_error = self.llm.reason_turn(
            state=session.current_state,
            candidate=candidate,
            assessments=session.field_assessments,
            active_field=session.active_field,
            pending_proposals=session.pending_proposals,
            recent_turns=recent_turns,
            user_message=cleaned_input,
        )

        if decision is None:
            err_reply = (
                "I'm having trouble connecting to my AI service right now. "
                "Please check the Groq API configuration and try sending your response again."
            )
            return self._respond_and_stay(
                session=session,
                candidate=candidate,
                message=err_reply,
                avatar_state=AvatarState.IDLE,
                api_error=api_error,
                synthesize_audio=False,
            )

        return self._apply_ai_decision(
            session=session,
            candidate=candidate,
            decision=decision,
            synthesize_audio=synthesize_audio,
        )

    def confirm_all_pending(
        self,
        session_id: str,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Explicit UI button handler confirming all currently staged pending updates."""
        session, candidate = self._load_session_and_candidate(session_id)
        if not session.pending_proposals:
            return self.handle_user_input(session_id, "Yes, that is correct", synthesize_audio=synthesize_audio)

        just_saved: list[FieldName] = []
        for proposal in list(session.pending_proposals):
            candidate = self._commit_field_update(session, candidate, proposal.field, proposal.proposed_value)
            just_saved.append(proposal.field)

        session.pending_proposals = []
        self._sync_legacy_pending_fields(session)
        return self._advance_after_mutations(
            session=session,
            candidate=candidate,
            just_saved_fields=just_saved,
            just_rejected_fields=[],
            validation_errors=[],
            preferred_next_field=None,
            ai_default_reply=None,
            synthesize_audio=synthesize_audio,
        )

    def reject_all_pending(
        self,
        session_id: str,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Explicit UI button handler rejecting currently staged pending updates."""
        session, candidate = self._load_session_and_candidate(session_id)
        if not session.pending_proposals:
            return self.handle_user_input(session_id, "No, I want to change it", synthesize_audio=synthesize_audio)

        just_rejected: list[FieldName] = []
        for proposal in list(session.pending_proposals):
            self.repo.record_rejected_proposal(
                candidate_id=candidate.candidate_id,
                session_id=session.session_id,
                field_name=proposal.field,
                previous_value=candidate.get_field_value(proposal.field),
                proposed_value=proposal.proposed_value,
            )
            just_rejected.append(proposal.field)

        first_rejected = just_rejected[0]
        session.pending_proposals = []
        self._sync_legacy_pending_fields(session)
        return self._advance_after_mutations(
            session=session,
            candidate=candidate,
            just_saved_fields=[],
            just_rejected_fields=just_rejected,
            validation_errors=[],
            preferred_next_field=first_rejected,
            ai_default_reply=None,
            synthesize_audio=synthesize_audio,
        )

    def _commit_field_update(
        self,
        session: VerificationSession,
        candidate: Candidate,
        field: FieldName,
        new_value: str,
    ) -> Candidate:
        """Persist a confirmed update to SQLite and mark the field VALID in session."""
        updated = self.repo.apply_confirmed_update(
            candidate_id=candidate.candidate_id,
            session_id=session.session_id,
            field_name=field,
            new_value=new_value,
        )
        session.field_assessments[field] = validate_field(
            field=field,
            value=new_value,
            needs_reconfirm=False,
            default_region=self.default_phone_region,
        )
        return updated

    def _apply_ai_decision(
        self,
        session: VerificationSession,
        candidate: Candidate,
        decision: GroqTurnDecision,
        synthesize_audio: bool,
    ) -> TurnOutput:
        candidate, just_saved, just_rejected = self._process_confirmations(
            session=session,
            candidate=candidate,
            decision=decision,
        )
        extracted_fields = {FieldName(u.field) for u in decision.extracted_updates}
        self._process_semantic_reviews(
            session=session,
            decision=decision,
            skip_fields=set(just_saved) | extracted_fields,
        )
        newly_staged, validation_errors = self._stage_extracted_updates(
            session=session,
            decision=decision,
        )

        self._sync_legacy_pending_fields(session)
        preferred = FieldName(decision.next_focus_field) if decision.next_focus_field else None

        return self._advance_after_mutations(
            session=session,
            candidate=candidate,
            just_saved_fields=just_saved,
            just_rejected_fields=just_rejected,
            validation_errors=validation_errors,
            preferred_next_field=preferred,
            ai_default_reply=decision.ava_reply,
            newly_staged=newly_staged,
            synthesize_audio=synthesize_audio,
        )

    def _process_confirmations(
        self,
        session: VerificationSession,
        candidate: Candidate,
        decision: GroqTurnDecision,
    ) -> tuple[Candidate, list[FieldName], list[FieldName]]:
        """Apply explicit confirm/reject decisions on staged or NEEDS_CONFIRMATION fields."""
        just_saved: list[FieldName] = []
        just_rejected: list[FieldName] = []

        for conf in decision.confirmations:
            field = FieldName(conf.field)
            proposal = next((p for p in session.pending_proposals if p.field == field), None)

            if proposal is not None:
                if conf.decision == "confirm":
                    candidate = self._commit_field_update(session, candidate, field, proposal.proposed_value)
                    just_saved.append(field)
                else:
                    self.repo.record_rejected_proposal(
                        candidate_id=candidate.candidate_id,
                        session_id=session.session_id,
                        field_name=field,
                        previous_value=candidate.get_field_value(field),
                        proposed_value=proposal.proposed_value,
                    )
                    just_rejected.append(field)
                session.pending_proposals = [p for p in session.pending_proposals if p.field != field]

            elif session.field_assessments[field].status == FieldStatus.NEEDS_CONFIRMATION:
                assessment = session.field_assessments[field]
                if conf.decision == "confirm":
                    val = assessment.normalized_value or assessment.raw_value or ""
                    candidate = self._commit_field_update(session, candidate, field, val)
                    just_saved.append(field)
                else:
                    session.field_assessments[field] = FieldAssessment(
                        field=field,
                        status=FieldStatus.INCOMPLETE,
                        raw_value=assessment.raw_value,
                        reason=f"Candidate indicated stored {field.label.lower()} needs updating.",
                        suggestion_hint=f"Please provide your current {field.label.lower()}.",
                    )
                    just_rejected.append(field)

        return candidate, just_saved, just_rejected

    @staticmethod
    def _process_semantic_reviews(
        session: VerificationSession,
        decision: GroqTurnDecision,
        skip_fields: set[FieldName],
    ) -> None:
        """Apply AI semantic assessments (e.g. stale or incomplete details)."""
        status_map = {
            "incomplete": FieldStatus.INCOMPLETE,
            "invalid": FieldStatus.INVALID,
            "needs_confirmation": FieldStatus.NEEDS_CONFIRMATION,
        }
        for review in decision.semantic_reviews:
            r_field = FieldName(review.field)
            if r_field in skip_fields or review.assessment not in status_map:
                continue
            cur = session.field_assessments[r_field]
            session.field_assessments[r_field] = FieldAssessment(
                field=r_field,
                status=status_map[review.assessment],
                raw_value=cur.raw_value,
                normalized_value=cur.normalized_value,
                reason=review.note or cur.reason,
                suggestion_hint=cur.suggestion_hint or f"Please share or confirm your {r_field.label.lower()}.",
            )

    def _stage_extracted_updates(
        self,
        session: VerificationSession,
        decision: GroqTurnDecision,
    ) -> tuple[list[PendingProposal], list[str]]:
        """Validate extracted field values and stage valid ones for explicit confirmation."""
        newly_staged: list[PendingProposal] = []
        validation_errors: list[str] = []

        for upd in decision.extracted_updates:
            u_field = FieldName(upd.field)
            raw_val = upd.value.strip()
            assessment = validate_field(
                field=u_field,
                value=raw_val,
                needs_reconfirm=False,
                default_region=self.default_phone_region,
            )
            if assessment.status != FieldStatus.VALID:
                validation_errors.append(f"{u_field.label}: {assessment.reason}")
                continue

            proposed_val = assessment.normalized_value or raw_val
            session.pending_proposals = [p for p in session.pending_proposals if p.field != u_field]
            proposal = PendingProposal(field=u_field, proposed_value=proposed_val)
            session.pending_proposals.append(proposal)
            newly_staged.append(proposal)

        return newly_staged, validation_errors

    def _advance_after_mutations(
        self,
        session: VerificationSession,
        candidate: Candidate,
        just_saved_fields: list[FieldName],
        just_rejected_fields: list[FieldName],
        validation_errors: list[str],
        preferred_next_field: Optional[FieldName],
        ai_default_reply: Optional[str],
        newly_staged: Optional[list[PendingProposal]] = None,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        queue = build_question_queue(session.field_assessments)
        if not queue and not session.pending_proposals:
            return self._complete_verification(
                session=session,
                candidate=candidate,
                just_saved_fields=just_saved_fields,
                synthesize_audio=synthesize_audio,
            )

        if session.pending_proposals:
            session.current_state = ConversationState.AWAITING_CONFIRMATION
            next_focus = session.pending_proposals[0].field
        else:
            session.current_state = ConversationState.AWAITING_CANDIDATE_RESPONSE
            next_focus = get_next_field(session.field_assessments, preferred_field=preferred_next_field)

        session.active_field = next_focus
        session.updated_at = utc_now_iso()
        self.repo.save_session(session)

        # Grounded response phrasing whenever Python modified state, rejected, or caught a validation error
        needs_grounded_rephrase = bool(
            just_saved_fields
            or just_rejected_fields
            or validation_errors
            or newly_staged
            or not ai_default_reply
        )

        api_error: Optional[str] = None
        if needs_grounded_rephrase:
            fallback_msg = self._build_grounded_fallback(
                session=session,
                just_saved=just_saved_fields,
                just_rejected=just_rejected_fields,
                validation_errors=validation_errors,
                next_focus=next_focus,
            )
            required_vals = [p.proposed_value for p in session.pending_proposals] if session.pending_proposals else None
            ava_msg, api_error = self.llm.phrase_outcome(
                candidate=candidate,
                assessments=session.field_assessments,
                pending_proposals=session.pending_proposals,
                just_saved_fields=just_saved_fields,
                just_rejected_fields=just_rejected_fields,
                validation_errors=validation_errors,
                next_focus_field=next_focus,
                is_complete=False,
                fallback_text=fallback_msg,
                required_substrings=required_vals,
            )
        else:
            ava_msg = ai_default_reply.strip()

        return self._record_ava_turn(
            session=session,
            candidate=candidate,
            ava_message=ava_msg,
            avatar_state=AvatarState.SPEAKING,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    def _complete_verification(
        self,
        session: VerificationSession,
        candidate: Candidate,
        just_saved_fields: list[FieldName],
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        now = utc_now_iso()
        session.current_state = ConversationState.HANDOFF
        session.active_field = None
        session.pending_field = None
        session.pending_value = None
        session.pending_proposals = []
        session.updated_at = now
        session.completed_at = now
        self.repo.save_session(session)
        self.repo.update_verification_status(
            candidate.candidate_id,
            VerificationStatus.VERIFIED,
            clear_reconfirm=True,
        )
        refreshed = self.repo.get_candidate(candidate.candidate_id) or candidate
        first_name = (refreshed.full_name or "there").split(" ")[0]
        fallback_msg = (
            f"Thank you, {first_name}! All of your personal details are verified and saved. "
            "I'll now hand you over to your HR interviewer—best of luck!"
        )
        ava_msg, api_error = self.llm.phrase_outcome(
            candidate=refreshed,
            assessments=session.field_assessments,
            pending_proposals=[],
            just_saved_fields=just_saved_fields,
            just_rejected_fields=[],
            validation_errors=[],
            next_focus_field=None,
            is_complete=True,
            fallback_text=fallback_msg,
        )
        return self._record_ava_turn(
            session=session,
            candidate=refreshed,
            ava_message=ava_msg,
            avatar_state=AvatarState.COMPLETED,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    def _respond_and_stay(
        self,
        session: VerificationSession,
        candidate: Candidate,
        message: str,
        avatar_state: AvatarState,
        api_error: Optional[str] = None,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        session.updated_at = utc_now_iso()
        self.repo.save_session(session)
        return self._record_ava_turn(
            session=session,
            candidate=candidate,
            ava_message=message,
            avatar_state=avatar_state,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    def _record_ava_turn(
        self,
        session: VerificationSession,
        candidate: Candidate,
        ava_message: str,
        avatar_state: AvatarState,
        api_error: Optional[str] = None,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        """Persist AVA's turn and return the finalized TurnOutput DTO."""
        self.repo.append_turn(
            ConversationTurn(
                session_id=session.session_id,
                speaker="AVA",
                message=ava_message,
                state_after=session.current_state,
            )
        )
        turns = self.repo.get_turns(session.session_id)
        return self._finalize_turn_output(
            session=session,
            candidate=candidate,
            ava_message=ava_message,
            avatar_state=avatar_state,
            turns=turns,
            api_error=api_error,
            synthesize_audio=synthesize_audio,
        )

    @staticmethod
    def _sync_legacy_pending_fields(session: VerificationSession) -> None:
        if session.pending_proposals:
            session.pending_field = session.pending_proposals[0].field
            session.pending_value = session.pending_proposals[0].proposed_value
        else:
            session.pending_field = None
            session.pending_value = None

    def _load_session_and_candidate(self, session_id: str) -> tuple[VerificationSession, Candidate]:
        session = self.repo.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found.")
        candidate = self.repo.get_candidate(session.candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate {session.candidate_id} not found.")
        return session, candidate

    @staticmethod
    def _fallback_greeting(
        candidate: Candidate,
        assessments: dict[FieldName, FieldAssessment],
    ) -> str:
        name_valid = assessments[FieldName.FULL_NAME].status == FieldStatus.VALID
        name = (candidate.full_name or "").split(" ")[0] if name_valid else "there"
        queue = build_question_queue(assessments)
        if not queue:
            return (
                f"Hi {name}, I'm AVA, your virtual HR assistant. "
                "All your profile details look complete and valid—ready to head into your HR interview!"
            )
        return (
            f"Hi {name}, I'm AVA, your virtual HR assistant. "
            "Before your HR interview starts, let's quickly verify a few details on your profile."
        )

    @staticmethod
    def _fallback_question(assessment: FieldAssessment) -> str:
        label = assessment.field.label.lower()
        if assessment.status == FieldStatus.MISSING:
            return f"Your {label} is currently missing. Could you share it with me?"
        if assessment.status == FieldStatus.NEEDS_CONFIRMATION:
            val = assessment.normalized_value or assessment.raw_value
            return f"We have '{val}' for your {label}. Is that still accurate?"
        return f"Your stored {label} ('{assessment.raw_value}') needs updating. {assessment.suggestion_hint}"

    def _build_grounded_fallback(
        self,
        session: VerificationSession,
        just_saved: list[FieldName],
        just_rejected: list[FieldName],
        validation_errors: list[str],
        next_focus: Optional[FieldName],
    ) -> str:
        parts: list[str] = []
        if just_saved:
            saved_labels = ", ".join(f.label.lower() for f in just_saved)
            parts.append(f"I've saved your {saved_labels}.")
        if just_rejected:
            rej_labels = ", ".join(f.label.lower() for f in just_rejected)
            parts.append(f"No problem, I did not update your {rej_labels}.")
        if validation_errors:
            parts.append(" ".join(validation_errors))
        if session.pending_proposals:
            summary = ", ".join(f"{p.field.label.lower()} as '{p.proposed_value}'" for p in session.pending_proposals)
            parts.append(f"Please confirm if I should save your {summary}.")
        elif next_focus:
            parts.append(self._fallback_question(session.field_assessments[next_focus]))
        return " ".join(parts).strip()

    @staticmethod
    def _avatar_for_state(state: ConversationState) -> AvatarState:
        if state in (ConversationState.VERIFICATION_COMPLETE, ConversationState.HANDOFF):
            return AvatarState.COMPLETED
        if state == ConversationState.VALIDATING_RESPONSE:
            return AvatarState.THINKING
        return AvatarState.IDLE

    def _finalize_turn_output(
        self,
        session: VerificationSession,
        candidate: Candidate,
        ava_message: str,
        avatar_state: AvatarState,
        turns: list[ConversationTurn],
        api_error: Optional[str] = None,
        synthesize_audio: bool = True,
    ) -> TurnOutput:
        audio_bytes: Optional[bytes] = None
        tts_error: Optional[str] = None
        if synthesize_audio and self.speech is not None and ava_message.strip():
            audio_bytes, tts_error = self.speech.synthesize_speech(ava_message)

        return TurnOutput(
            session=session,
            candidate=candidate,
            ava_message=ava_message,
            avatar_state=avatar_state,
            audio_bytes=audio_bytes,
            tts_error=tts_error,
            api_error=api_error,
            question_queue=build_question_queue(session.field_assessments),
            verified_count=count_verified_fields(session.field_assessments),
            total_fields=len(FIELD_ORDER),
            llm_mode=self.llm.mode_label,
            recent_turns=turns,
        )
