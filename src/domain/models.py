"""Core domain models, enums, and structured AI contracts for AVA."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class FieldName(str, Enum):
    """Candidate profile fields subject to verification."""

    FULL_NAME = "full_name"
    EMAIL = "email"
    PHONE = "phone"
    ADDRESS = "address"

    @property
    def label(self) -> str:
        """Return human-readable label for UI and dialogue."""
        labels = {
            FieldName.FULL_NAME: "Name",
            FieldName.EMAIL: "Email Address",
            FieldName.PHONE: "Phone Number",
            FieldName.ADDRESS: "Residential Address",
        }
        return labels[self]


FIELD_ORDER: tuple[FieldName, ...] = (
    FieldName.FULL_NAME,
    FieldName.EMAIL,
    FieldName.PHONE,
    FieldName.ADDRESS,
)


class FieldStatus(str, Enum):
    """Verification status for each candidate profile field."""

    VALID = "VALID"
    MISSING = "MISSING"
    INVALID = "INVALID"
    INCOMPLETE = "INCOMPLETE"
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"


class ConversationState(str, Enum):
    """Backend conversation lifecycle states."""

    INITIALIZATION = "INITIALIZATION"
    GREETING = "GREETING"
    FIELD_VERIFICATION = "FIELD_VERIFICATION"
    AWAITING_CANDIDATE_RESPONSE = "AWAITING_CANDIDATE_RESPONSE"
    VALIDATING_RESPONSE = "VALIDATING_RESPONSE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    SAVING_CORRECTION = "SAVING_CORRECTION"
    VERIFICATION_COMPLETE = "VERIFICATION_COMPLETE"
    HANDOFF = "HANDOFF"


class AvatarState(str, Enum):
    """Five visual animation states required for the AVA character."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    COMPLETED = "completed"


class VerificationStatus(str, Enum):
    """Overall candidate verification status stored in SQLite."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    VERIFIED = "VERIFIED"


class ConfirmationStatus(str, Enum):
    """Audit outcome recorded in correction_history."""

    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


class FieldAssessment(BaseModel):
    """Combined deterministic + AI verification status for a candidate field."""

    field: FieldName
    status: FieldStatus
    raw_value: Optional[str] = None
    normalized_value: Optional[str] = None
    reason: str = ""
    suggestion_hint: str = ""

    @property
    def needs_attention(self) -> bool:
        """Whether this field must be addressed before verification completes."""
        return self.status != FieldStatus.VALID


class Candidate(BaseModel):
    """Candidate profile stored in SQLite."""

    candidate_id: int
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    needs_reconfirm: bool = False
    verification_status: VerificationStatus = VerificationStatus.PENDING
    updated_at: str = ""

    def get_field_value(self, field: FieldName) -> Optional[str]:
        """Return the current stored string value for the requested field."""
        return getattr(self, field.value)


class CorrectionRecord(BaseModel):
    """Audit history entry for a candidate field update attempt."""

    history_id: int
    candidate_id: int
    session_id: str
    field_name: FieldName
    previous_value: Optional[str] = None
    updated_value: Optional[str] = None
    confirmation_status: ConfirmationStatus
    created_at: str


class ConversationTurn(BaseModel):
    """Single message turn persisted for context and session resumption."""

    turn_id: Optional[int] = None
    session_id: str
    speaker: Literal["AVA", "CANDIDATE"]
    message: str
    state_after: ConversationState
    created_at: str = ""


class PendingProposal(BaseModel):
    """Candidate-provided value staged for explicit confirmation before DB commit."""

    field: FieldName
    proposed_value: str


class VerificationSession(BaseModel):
    """Persisted verification session state enabling clean resumption."""

    session_id: str
    candidate_id: int
    current_state: ConversationState
    active_field: Optional[FieldName] = None
    pending_field: Optional[FieldName] = None
    pending_value: Optional[str] = None
    pending_proposals: list[PendingProposal] = Field(default_factory=list)
    field_assessments: dict[FieldName, FieldAssessment]
    started_at: str
    updated_at: str
    completed_at: Optional[str] = None


class ExtractedFieldUpdate(BaseModel):
    """Single detail extracted by Groq LLM from candidate speech/text."""

    field: Literal["full_name", "email", "phone", "address"]
    value: str = Field(min_length=1)


class ConfirmationAction(BaseModel):
    """Explicit confirmation or rejection decision extracted by Groq LLM."""

    field: Literal["full_name", "email", "phone", "address"]
    decision: Literal["confirm", "reject"]


class FieldSemanticReview(BaseModel):
    """Optional semantic review from Groq LLM for completeness/ambiguity."""

    field: Literal["full_name", "email", "phone", "address"]
    assessment: Literal["complete", "incomplete", "needs_confirmation", "invalid"]
    note: str = ""


class GroqTurnDecision(BaseModel):
    """Structured reasoning output returned by Groq LLM for dynamic conversation."""

    intent: Literal[
        "provide_info",
        "confirm_pending",
        "reject_pending",
        "mixed_update_and_confirm",
        "clarify_or_unclear",
        "off_topic_question",
        "greeting",
        "repeat_request",
    ]
    extracted_updates: list[ExtractedFieldUpdate] = Field(default_factory=list)
    confirmations: list[ConfirmationAction] = Field(default_factory=list)
    semantic_reviews: list[FieldSemanticReview] = Field(default_factory=list)
    next_focus_field: Optional[Literal["full_name", "email", "phone", "address"]] = None
    ava_reply: str = Field(min_length=2)


class TurnOutput(BaseModel):
    """Frontend-ready DTO returned by the backend service after every interaction."""

    session: VerificationSession
    candidate: Candidate
    ava_message: str
    avatar_state: AvatarState
    audio_bytes: Optional[bytes] = None
    audio_mime: str = "audio/wav"
    tts_error: Optional[str] = None
    api_error: Optional[str] = None
    question_queue: list[FieldName]
    verified_count: int
    total_fields: int = 4
    llm_mode: str = "Groq LLM"
    recent_turns: list[ConversationTurn] = Field(default_factory=list)
