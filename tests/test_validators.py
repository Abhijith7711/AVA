"""Unit tests for deterministic technical validators (email-validator & phonenumbers)."""

import unittest

from src.domain.models import Candidate, FieldName, FieldStatus
from src.domain.planner import build_question_queue
from src.domain.validators import (
    validate_address,
    validate_email,
    validate_full_name,
    validate_phone,
    validate_profile,
)


class TestValidatorsAndPlanner(unittest.TestCase):
    def test_rahul_kumar_canonical_profile(self) -> None:
        candidate = Candidate(
            candidate_id=1,
            full_name="Rahul Kumar",
            email="hiii",
            phone="98765432101",
            address="Kochi",
        )
        assessments = validate_profile(candidate)
        self.assertEqual(assessments[FieldName.FULL_NAME].status, FieldStatus.VALID)
        self.assertEqual(assessments[FieldName.EMAIL].status, FieldStatus.INVALID)
        self.assertEqual(assessments[FieldName.PHONE].status, FieldStatus.INVALID)
        self.assertEqual(assessments[FieldName.ADDRESS].status, FieldStatus.INCOMPLETE)

        queue = build_question_queue(assessments)
        self.assertEqual(queue, [FieldName.EMAIL, FieldName.PHONE, FieldName.ADDRESS])
        self.assertNotIn(FieldName.FULL_NAME, queue)

    def test_all_valid_profile_produces_empty_queue(self) -> None:
        candidate = Candidate(
            candidate_id=2,
            full_name="Ananya ",
            email="ananya@gmail.com",
            phone="+91 9847012345",
            address="Flat 4B, Skyline Apartments, MG Road, Kochi, Kerala 682016",
        )
        assessments = validate_profile(candidate)
        self.assertEqual(build_question_queue(assessments), [])

    def test_missing_and_needs_confirmation_statuses(self) -> None:
        candidate = Candidate(
            candidate_id=3,
            full_name="Vikram",
            email="",
            phone="9895011223",
            address="MG Road, Ernakulam",
            needs_reconfirm=True,
        )
        assessments = validate_profile(candidate)
        self.assertEqual(assessments[FieldName.FULL_NAME].status, FieldStatus.VALID)
        self.assertEqual(assessments[FieldName.EMAIL].status, FieldStatus.MISSING)
        self.assertEqual(assessments[FieldName.PHONE].status, FieldStatus.NEEDS_CONFIRMATION)
        self.assertEqual(assessments[FieldName.ADDRESS].status, FieldStatus.INCOMPLETE)

    def test_email_validator_library_cases(self) -> None:
        self.assertEqual(validate_email(None).status, FieldStatus.MISSING)
        self.assertEqual(validate_email("   ").status, FieldStatus.MISSING)
        self.assertEqual(validate_email("hiii").status, FieldStatus.INVALID)
        self.assertEqual(validate_email("rahul@gmail").status, FieldStatus.INVALID)
        self.assertEqual(validate_email("rahul..k@gmail.com").status, FieldStatus.INVALID)
        res = validate_email("  Rahul.Kumar@Gmail.com ")
        self.assertEqual(res.status, FieldStatus.VALID)
        self.assertEqual(res.normalized_value, "rahul.kumar@gmail.com")
        self.assertEqual(validate_email("x@gmail.com").status, FieldStatus.NEEDS_CONFIRMATION)
        self.assertEqual(validate_email("rahul@mailinator.com").status, FieldStatus.NEEDS_CONFIRMATION)

    def test_phonenumbers_library_cases(self) -> None:
        self.assertEqual(validate_phone("").status, FieldStatus.MISSING)
        self.assertEqual(validate_phone("98765432101").status, FieldStatus.INVALID)
        self.assertEqual(validate_phone("12345").status, FieldStatus.INVALID)
        self.assertEqual(validate_phone("0000000000").status, FieldStatus.INVALID)
        self.assertEqual(validate_phone("abc9876543").status, FieldStatus.INVALID)

        valid_in = validate_phone("9876543210")
        self.assertEqual(valid_in.status, FieldStatus.VALID)
        self.assertEqual(valid_in.normalized_value, "+91 98765 43210")

        valid_intl = validate_phone("+1 4155552671")
        self.assertEqual(valid_intl.status, FieldStatus.VALID)
        self.assertEqual(valid_intl.normalized_value, "+1 415-555-2671")

    def test_address_and_name_edge_cases(self) -> None:
        self.assertEqual(validate_full_name("Rahul").status, FieldStatus.VALID)
        self.assertEqual(validate_full_name("R.").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_full_name("Rahul123").status, FieldStatus.INVALID)
        self.assertEqual(validate_address("Kochi").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("MG Road, Kochi").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("Kochi, 682016").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("12345 Main Street, Springfield").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("aa, bb, cc, 682016").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("Kochi Kochi Kochi 682016").status, FieldStatus.INCOMPLETE)
        self.assertEqual(validate_address("none").status, FieldStatus.INVALID)
        valid_addr = validate_address("House 14, Panampilly Nagar, Kochi, Kerala 682036")
        self.assertEqual(valid_addr.status, FieldStatus.VALID)
        self.assertEqual(validate_address("12 MG Road Kochi 682 016").status, FieldStatus.VALID)
        self.assertEqual(validate_address("221B Baker Street, London NW1 6XE").status, FieldStatus.VALID)
        self.assertEqual(validate_address("1600 Amphitheatre Pkwy, Mountain View, CA 94043").status, FieldStatus.VALID)


if __name__ == "__main__":
    unittest.main()
