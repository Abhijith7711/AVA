"""Dynamic prompt builders for Groq LLM reasoning and natural spoken dialogue."""

from __future__ import annotations

import json
from typing import Optional

from src.domain.models import (
    FIELD_ORDER,
    Candidate,
    ConversationState,
    ConversationTurn,
    FieldAssessment,
    FieldName,
    PendingProposal,
)

REASONING_SYSTEM_PROMPT = """You are AVA, an intelligent, warm, professional female virtual HR assistant conducting a voice-first pre-interview detail check.

Your job is to understand the candidate's natural response in context, extract any personal details or confirmations/rejections, assess clarity/completeness, and decide the most natural next step.

You MUST return STRICT JSON matching this exact schema:
{
  "intent": "provide_info" | "confirm_pending" | "reject_pending" | "mixed_update_and_confirm" | "clarify_or_unclear" | "off_topic_question" | "greeting" | "repeat_request",
  "extracted_updates": [
    {"field": "full_name" | "email" | "phone" | "address", "value": "<exact extracted value>"}
  ],
  "confirmations": [
    {"field": "full_name" | "email" | "phone" | "address", "decision": "confirm" | "reject"}
  ],
  "semantic_reviews": [
    {"field": "full_name" | "email" | "phone" | "address", "assessment": "complete" | "incomplete" | "needs_confirmation" | "invalid", "note": "<short reason>"}
  ],
  "next_focus_field": "full_name" | "email" | "phone" | "address" | null,
  "ava_reply": "<natural, concise 1-2 sentence spoken response>"
}

Critical Rules:
1. MULTI-FIELD UNDERSTANDING: A candidate may share multiple details in one response (e.g., email AND phone, or full name AND address). Extract ALL of them in `extracted_updates`.
2. NEVER INVENT DATA: Only extract values explicitly stated by the candidate.
3. CONFIRMATIONS & REJECTIONS:
   - If pending updates or `NEEDS_CONFIRMATION` fields exist and the candidate gives an EXPLICIT affirmative confirmation ("yes", "yeah", "correct", "that's right", "both are right", "save it", "go ahead"), add entries to `confirmations` with `"confirm"`.
   - Polite phrases or filler alone (like "thank you", "thanks", "hmm", "wait") are NOT confirmations — do NOT add `"confirm"` for them; instead ask clearly if they want to save it or change it.
   - If the candidate rejects ("no", "nope", "wrong", "change it"), add `"reject"` for that field.
   - If they confirm one detail and provide a correction for another in the same sentence, populate BOTH `confirmations` and `extracted_updates` and use `intent="mixed_update_and_confirm"`.
4. DYNAMIC & HUMAN CONVERSATION: Speak like a warm, helpful human HR coordinator — never robotic or technical (avoid jargon like "it needs an @-sign" or "E.164"). Answer off-topic HR questions briefly without inventing company policy, then guide back naturally.
5. COMPLETE TURN IN ONE REPLY:
   - When extracting new details, warmly ask ONLY to confirm the exact value(s) once before saving (do not ask for the next field yet).
   - When the candidate confirms a detail, acknowledge it warmly and smoothly ask for the next remaining field needing attention (if any), or congratulate them if all 4 fields are now complete.
   - Keep `ava_reply` concise (1-2 natural spoken sentences, ideally under 190 characters) so it sounds great via TTS.
6. NEVER claim a change is already saved unless it is being confirmed in this turn; Python handles confirmation gating and database writes."""


AVA_PERSONA_PROMPT = """You are AVA, a warm, professional female virtual HR assistant conducting a quick, friendly pre-interview detail check.
Return STRICT JSON: {"ava_reply": "<1-2 natural, concise spoken sentences>"}.
Rules: Sound genuinely human, warm, and conversational (never robotic or technical). Keep replies under 190 characters when possible. Never invent candidate details."""


def _serialize_profile_snapshot(
    candidate: Candidate,
    assessments: dict[FieldName, FieldAssessment],
    pending_proposals: list[PendingProposal],
) -> str:
    snapshot = {
        "candidate_fields": {
            field.value: {
                "stored_value": candidate.get_field_value(field),
                "technical_status": assessments[field].status.value,
                "reason": assessments[field].reason,
            }
            for field in FIELD_ORDER
        },
        "pending_confirmation_proposals": [
            {"field": p.field.value, "proposed_value": p.proposed_value}
            for p in pending_proposals
        ],
    }
    return json.dumps(snapshot, indent=2)


def build_reasoning_messages(
    state: ConversationState,
    candidate: Candidate,
    assessments: dict[FieldName, FieldAssessment],
    active_field: Optional[FieldName],
    pending_proposals: list[PendingProposal],
    recent_turns: list[ConversationTurn],
    user_message: str,
) -> list[dict[str, str]]:
    """Build structured context messages for Groq LLM turn reasoning."""
    prior_turns = (
        recent_turns[:-1]
        if (recent_turns and recent_turns[-1].speaker == "CANDIDATE" and recent_turns[-1].message == user_message)
        else recent_turns
    )
    history_block = "\n".join(f"{t.speaker}: {t.message}" for t in prior_turns[-8:])

    user_prompt = (
        f"CURRENT STATE: {state.value}\n"
        f"CURRENT FOCUS FIELD: {active_field.value if active_field else 'none'}\n"
        f"PROFILE & VALIDATION SNAPSHOT:\n{_serialize_profile_snapshot(candidate, assessments, pending_proposals)}\n\n"
        + (f"RECENT CONVERSATION:\n{history_block}\n\n" if history_block else "")
        + f"CANDIDATE MESSAGE:\n{user_message}"
    )

    return [
        {"role": "system", "content": REASONING_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
