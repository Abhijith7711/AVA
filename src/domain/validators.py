"""Technical field validation using email-validator, phonenumbers, and Python checks.

Technical format checks (email syntax, phone validity, missing/placeholder checks)
remain deterministic in Python, while Groq LLM provides semantic/contextual
reasoning for ambiguous, incomplete, or conversational inputs.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from email_validator import EmailNotValidError, validate_email as check_email_syntax
import phonenumbers
from phonenumbers import NumberParseException, PhoneNumberFormat

from src.domain.models import (
    FIELD_ORDER,
    Candidate,
    FieldAssessment,
    FieldName,
    FieldStatus,
)

_PLACEHOLDERS = {
    "na",
    "n/a",
    "none",
    "null",
    "nil",
    "unknown",
    "test",
    "testing",
    "asdf",
    "qwerty",
    "xxx",
    "tbd",
    "same",
    "-",
    "--",
    ".",
}

_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z\s.\-']+$")
_INDIAN_PIN_PATTERN = re.compile(r"\b[1-9]\d{5}\b")
_INTL_POSTAL_PATTERN = re.compile(
    r"(?:\b\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b)",
    re.IGNORECASE,
)


def _clean_text(value: Optional[str]) -> str:
    """Normalize whitespace and return stripped string (empty if None)."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _finalize_valid_or_reconfirm(
    field: FieldName,
    raw_value: Optional[str],
    normalized: str,
    needs_reconfirm: bool,
    valid_reason: str,
    reconfirm_hint: str,
) -> FieldAssessment:
    """Return NEEDS_CONFIRMATION or VALID assessment uniformly."""
    if needs_reconfirm:
        return FieldAssessment(
            field=field,
            status=FieldStatus.NEEDS_CONFIRMATION,
            raw_value=raw_value,
            normalized_value=normalized,
            reason=f"Stored {field.label.lower()} requires candidate confirmation.",
            suggestion_hint=reconfirm_hint,
        )
    return FieldAssessment(
        field=field,
        status=FieldStatus.VALID,
        raw_value=raw_value,
        normalized_value=normalized,
        reason=valid_reason,
    )


def validate_full_name(value: Optional[str]) -> FieldAssessment:
    """Validate candidate full name."""
    cleaned = _clean_text(value)
    if not cleaned:
        return FieldAssessment(
            field=FieldName.FULL_NAME,
            status=FieldStatus.MISSING,
            raw_value=value,
            reason="Full name is missing.",
            suggestion_hint="Please share your full name (first and last name).",
        )

    if cleaned.lower() in _PLACEHOLDERS or any(ch.isdigit() for ch in cleaned):
        return FieldAssessment(
            field=FieldName.FULL_NAME,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason="Full name contains invalid characters or placeholder text.",
            suggestion_hint="Please provide your real full name using letters only.",
        )

    if not _NAME_PATTERN.match(cleaned):
        return FieldAssessment(
            field=FieldName.FULL_NAME,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason="Full name contains unsupported symbols.",
            suggestion_hint="Please provide your full name without numbers or special symbols.",
        )

    tokens = [tok.strip(".-'") for tok in cleaned.split(" ") if tok.strip(".-'")]
    if not tokens or not any(len(tok) >= 2 for tok in tokens):
        return FieldAssessment(
            field=FieldName.FULL_NAME,
            status=FieldStatus.INCOMPLETE,
            raw_value=value,
            reason="Name is too short.",
            suggestion_hint="Please share your name.",
        )

    normalized = " ".join(part.capitalize() if part.islower() else part for part in cleaned.split(" "))
    return FieldAssessment(
        field=FieldName.FULL_NAME,
        status=FieldStatus.VALID,
        raw_value=value,
        normalized_value=normalized,
        reason="Name is valid.",
    )


def validate_email(value: Optional[str], needs_reconfirm: bool = False) -> FieldAssessment:
    """Validate email syntax deterministically using the email-validator library."""
    cleaned = _clean_text(value)
    if not cleaned:
        return FieldAssessment(
            field=FieldName.EMAIL,
            status=FieldStatus.MISSING,
            raw_value=value,
            reason="Email address is missing.",
            suggestion_hint="Please provide a valid email address (for example, name@example.com).",
        )

    if cleaned.lower() in _PLACEHOLDERS:
        return FieldAssessment(
            field=FieldName.EMAIL,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason=f"'{cleaned}' is not a valid email address.",
            suggestion_hint="Please provide a valid email such as name@gmail.com.",
        )

    try:
        info = check_email_syntax(cleaned, check_deliverability=False)
        normalized = info.normalized.lower()
    except EmailNotValidError as exc:
        return FieldAssessment(
            field=FieldName.EMAIL,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason=f"'{cleaned}' is not a valid email address ({exc}).",
            suggestion_hint="Please provide a valid email such as name@gmail.com.",
        )

    return _finalize_valid_or_reconfirm(
        field=FieldName.EMAIL,
        raw_value=value,
        normalized=normalized,
        needs_reconfirm=needs_reconfirm,
        valid_reason="Email address is valid.",
        reconfirm_hint=f"Please confirm whether {normalized} is still your current email.",
    )


def validate_phone(
    value: Optional[str],
    needs_reconfirm: bool = False,
    default_region: str = "IN",
) -> FieldAssessment:
    """Validate phone number deterministically using Google's phonenumbers library."""
    cleaned = _clean_text(value)
    if not cleaned:
        return FieldAssessment(
            field=FieldName.PHONE,
            status=FieldStatus.MISSING,
            raw_value=value,
            reason="Phone number is missing.",
            suggestion_hint="Please provide a valid 10-digit mobile number or an international number with + country code.",
        )

    if cleaned.lower() in _PLACEHOLDERS or re.search(r"[A-Za-z]", cleaned):
        return FieldAssessment(
            field=FieldName.PHONE,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason="Phone number contains letters or invalid placeholder text.",
            suggestion_hint="Please share digits only (e.g., 9876543210 or +91 9876543210).",
        )

    try:
        parsed = phonenumbers.parse(cleaned, default_region)
        if not phonenumbers.is_valid_number(parsed):
            return FieldAssessment(
                field=FieldName.PHONE,
                status=FieldStatus.INVALID,
                raw_value=value,
                reason=f"'{cleaned}' is not a valid phone number for region {default_region} or E.164.",
                suggestion_hint="Please provide a valid 10-digit mobile number (e.g., 9876543210) or +country code.",
            )
        normalized = phonenumbers.format_number(parsed, PhoneNumberFormat.INTERNATIONAL)
    except NumberParseException as exc:
        return FieldAssessment(
            field=FieldName.PHONE,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason=f"Could not parse '{cleaned}' as a valid phone number ({exc}).",
            suggestion_hint="Please provide a valid 10-digit mobile number or include your country code.",
        )

    return _finalize_valid_or_reconfirm(
        field=FieldName.PHONE,
        raw_value=value,
        normalized=normalized,
        needs_reconfirm=needs_reconfirm,
        valid_reason="Phone number is valid.",
        reconfirm_hint=f"Please confirm whether {normalized} is still your active number.",
    )


def validate_address(value: Optional[str], needs_reconfirm: bool = False) -> FieldAssessment:
    """Validate residential address technical completeness (street/area + city + postal/PIN)."""
    cleaned = _clean_text(value)
    if not cleaned:
        return FieldAssessment(
            field=FieldName.ADDRESS,
            status=FieldStatus.MISSING,
            raw_value=value,
            reason="Residential address is missing.",
            suggestion_hint="Please provide your house/street, locality/city, and PIN/postal code.",
        )

    if cleaned.lower() in _PLACEHOLDERS or len(cleaned) < 4 or not re.search(r"[A-Za-z]{2,}", cleaned):
        return FieldAssessment(
            field=FieldName.ADDRESS,
            status=FieldStatus.INVALID,
            raw_value=value,
            reason="Residential address does not contain valid location details.",
            suggestion_hint="Please share your full street address, city, and PIN/postal code.",
        )

    has_postal = bool(_INDIAN_PIN_PATTERN.search(cleaned) or _INTL_POSTAL_PATTERN.search(cleaned))
    comma_parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    word_count = len(cleaned.split(" "))

    text_without_postal = _INDIAN_PIN_PATTERN.sub("", _INTL_POSTAL_PATTERN.sub("", cleaned)).strip(" ,-")
    alpha_words = [w for w in re.split(r"[\s,]+", text_without_postal) if re.search(r"[A-Za-z]", w)]

    missing_parts: list[str] = []
    if len(comma_parts) < 3 and len(alpha_words) < 4:
        missing_parts.append("house/street and locality/city details")
    if not has_postal:
        missing_parts.append("a valid PIN or postal code")

    if missing_parts or word_count < 3:
        missing_desc = " and ".join(missing_parts) if missing_parts else "full street, city, and PIN code details"
        return FieldAssessment(
            field=FieldName.ADDRESS,
            status=FieldStatus.INCOMPLETE,
            raw_value=value,
            reason=f"Address '{cleaned}' is incomplete; missing {missing_desc}.",
            suggestion_hint="Please provide your house/flat number, street/area, city, and 6-digit PIN code.",
        )

    return _finalize_valid_or_reconfirm(
        field=FieldName.ADDRESS,
        raw_value=value,
        normalized=cleaned,
        needs_reconfirm=needs_reconfirm,
        valid_reason="Residential address is complete.",
        reconfirm_hint=f"Please confirm whether '{cleaned}' is still your current residential address.",
    )


def validate_field(
    field: FieldName,
    value: Optional[str],
    needs_reconfirm: bool = False,
    default_region: str = "IN",
) -> FieldAssessment:
    """Dispatch technical validation for a specific candidate field."""
    if field == FieldName.FULL_NAME:
        return validate_full_name(value)
    if field == FieldName.EMAIL:
        return validate_email(value, needs_reconfirm=needs_reconfirm)
    if field == FieldName.PHONE:
        return validate_phone(value, needs_reconfirm=needs_reconfirm, default_region=default_region)
    if field == FieldName.ADDRESS:
        return validate_address(value, needs_reconfirm=needs_reconfirm)
    raise ValueError(f"Unsupported field: {field}")


def validate_profile(
    candidate: Candidate,
    confirmed_fields: Optional[Iterable[FieldName]] = None,
    default_region: str = "IN",
) -> dict[FieldName, FieldAssessment]:
    """Independently validate every field on a candidate profile."""
    confirmed_set = set(confirmed_fields or ())
    assessments: dict[FieldName, FieldAssessment] = {}
    for field in FIELD_ORDER:
        apply_reconfirm = (
            candidate.needs_reconfirm
            and field != FieldName.FULL_NAME
            and field not in confirmed_set
        )
        assessments[field] = validate_field(
            field=field,
            value=candidate.get_field_value(field),
            needs_reconfirm=apply_reconfirm,
            default_region=default_region,
        )
    return assessments
