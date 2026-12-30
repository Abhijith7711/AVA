"""Integration tests for SQLite repository, transactional updates, and audit logs."""

import tempfile
import unittest
from pathlib import Path

from src.db.repository import CandidateRepository
from src.domain.models import ConfirmationStatus, FieldName, VerificationStatus


class TestCandidateRepository(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_ava.db"
        self.repo = CandidateRepository(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_seed_candidates_loaded(self) -> None:
        candidates = self.repo.list_candidates()
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].full_name, "Rahul Kumar")
        self.assertEqual(candidates[0].email, "hiii")

    def test_confirmed_and_rejected_audit_with_session(self) -> None:
        from src.db.schema import utc_now_iso
        from src.domain.models import ConversationState, VerificationSession
        from src.domain.validators import validate_profile

        candidate = self.repo.get_candidate(1)
        assert candidate is not None
        now = utc_now_iso()
        session = VerificationSession(
            session_id="sess_001",
            candidate_id=1,
            current_state=ConversationState.AWAITING_CONFIRMATION,
            active_field=FieldName.EMAIL,
            pending_field=FieldName.EMAIL,
            pending_value="rahul@gmail.com",
            field_assessments=validate_profile(candidate),
            started_at=now,
            updated_at=now,
        )
        self.repo.save_session(session)

        self.repo.record_rejected_proposal(
            candidate_id=1,
            session_id="sess_001",
            field_name=FieldName.EMAIL,
            previous_value="hiii",
            proposed_value="wrong@gmail.com",
        )
        still_old = self.repo.get_candidate(1)
        assert still_old is not None
        self.assertEqual(still_old.email, "hiii")

        updated = self.repo.apply_confirmed_update(
            candidate_id=1,
            session_id="sess_001",
            field_name=FieldName.EMAIL,
            new_value="rahul@gmail.com",
        )
        self.assertEqual(updated.email, "rahul@gmail.com")

        self.repo.update_verification_status(1, VerificationStatus.VERIFIED, clear_reconfirm=True)
        final_candidate = self.repo.get_candidate(1)
        assert final_candidate is not None
        self.assertEqual(final_candidate.verification_status, VerificationStatus.VERIFIED)

        history = self.repo.get_correction_history(1)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].confirmation_status, ConfirmationStatus.CONFIRMED)
        self.assertEqual(history[0].previous_value, "hiii")
        self.assertEqual(history[0].updated_value, "rahul@gmail.com")
        self.assertEqual(history[1].confirmation_status, ConfirmationStatus.REJECTED)


if __name__ == "__main__":
    unittest.main()
