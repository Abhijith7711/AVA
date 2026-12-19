"""Minimal question planner that selects only fields needing attention."""

from __future__ import annotations

from typing import Optional

from src.domain.models import FIELD_ORDER, FieldAssessment, FieldName, FieldStatus


def build_question_queue(assessments: dict[FieldName, FieldAssessment]) -> list[FieldName]:
    """Return ordered list of fields that are not yet VALID.

    VALID fields are never added to the queue so candidates are never asked
    unnecessary reconfirmation questions.
    """
    return [
        field
        for field in FIELD_ORDER
        if assessments[field].status != FieldStatus.VALID
    ]


def get_next_field(
    assessments: dict[FieldName, FieldAssessment],
    preferred_field: Optional[FieldName] = None,
) -> Optional[FieldName]:
    """Return the next field to ask, honoring preferred_field if it still needs attention."""
    queue = build_question_queue(assessments)
    if not queue:
        return None
    if preferred_field and preferred_field in queue:
        return preferred_field
    return queue[0]


def count_verified_fields(assessments: dict[FieldName, FieldAssessment]) -> int:
    """Count how many of the 4 fields are currently VALID."""
    return sum(1 for field in FIELD_ORDER if assessments[field].status == FieldStatus.VALID)
