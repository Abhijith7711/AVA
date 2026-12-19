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
   - If pending updates or `NEEDS_CONFIRMATION` fields exist and the candidate confirms ("yes", "both are right", "save the email"), add entries to `confirmations` with `"confirm"`.
   - If the candidate rejects ("no, the phone is wrong"), add `"reject"` for that field.
   - If they confirm one detail and provide a correction for another in the same sentence, populate BOTH `confirmations` and `extracted_updates` and use `intent="mixed_update_and_confirm"`.
4. DYNAMIC & NATURAL: Do not follow a robotic checklist if the candidate naturally steers to another field or asks a question. Answer off-topic HR questions briefly without inventing company policy, then guide back naturally.
5. SPOKEN-FRIENDLY REPLY: Keep `ava_reply` warm, clear, and concise (1-2 sentences, ideally under 190 characters when possible) so it sounds natural when spoken aloud via TTS.
6. NEVER claim a change is already saved unless it is being confirmed in this turn; Python handles confirmation gating and database writes."""


GREETING_SYSTEM_PROMPT = """You are AVA, a warm, professional female virtual HR assistant greeting a candidate before their HR interview.
Return STRICT JSON: {"ava_reply": "<1-2 concise, friendly spoken sentences introducing yourself as AVA and briefly explaining the quick profile check>"}.
Keep it warm, conversational, and concise (under 180 characters when possible). Never invent personal details."""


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


def build_greeting_messages(
    candidate: Candidate,
    assessments: dict[FieldName, FieldAssessment],
) -> list[dict[str, str]]:
    """Build prompt for AVA's dynamic opening greeting."""
    fields_needing_attention = [
        f"{f.label} ({assessments[f].status.value})"
        for f in FIELD_ORDER
        if assessments[f].needs_attention
    ]
    summary = (
        f"Candidate name: {candidate.full_name or 'Candidate'}\n"
        f"Fields needing verification: {', '.join(fields_needing_attention) if fields_needing_attention else 'None (all 4 fields are already valid)'}\n"
        "Introduce yourself as AVA and invite the candidate to begin (or proceed straight to their HR interview if all fields are valid)."
    )
    return [
        {"role": "system", "content": GREETING_SYSTEM_PROMPT},
        {"role": "user", "content": summary},
    ]


def build_followup_messages(
    candidate: Candidate,
    assessments: dict[FieldName, FieldAssessment],
    pending_proposals: list[PendingProposal],
    just_saved_fields: list[FieldName],
    just_rejected_fields: list[FieldName],
    validation_errors: list[str],
    next_focus_field: Optional[FieldName],
    is_complete: bool,
) -> list[dict[str, str]]:
    """Ask Groq LLM to phrase AVA's reply grounded in exact validation & DB outcomes."""
    facts = {
        "candidate_name": candidate.full_name or "Candidate",
        "just_saved_fields": [f.label for f in just_saved_fields],
        "just_rejected_fields": [f.label for f in just_rejected_fields],
        "validation_errors_from_python": validation_errors,
        "pending_confirmation_proposals": [
            {"field": p.field.label, "proposed_value": p.proposed_value}
            for p in pending_proposals
        ],
        "remaining_fields_needing_attention": [
            {"field": f.label, "status": assessments[f].status.value, "stored": assessments[f].raw_value}
            for f in FIELD_ORDER
            if assessments[f].needs_attention
        ],
        "next_focus_field": next_focus_field.label if next_focus_field else None,
        "all_verified_and_complete": is_complete,
    }
    instruction = (
        "Phrase AVA's natural spoken reply (1-2 concise sentences) strictly matching these verified facts:\n"
        f"{json.dumps(facts, indent=2)}\n"
        "Rules: Mention exact `proposed_value` when asking for confirmation. "
        "Explain any `validation_errors_from_python` clearly. "
        "If `all_verified_and_complete` is true, warmly congratulate the candidate and hand off to the HR interview. "
        'Return STRICT JSON: {"ava_reply": "..."}.'
    )
    return [
        {"role": "system", "content": GREETING_SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
