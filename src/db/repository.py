"""SQLite repository handling candidate profiles, sessions, turns, and audit logs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

from src.db.schema import SEED_CANDIDATES, initialize_database, utc_now_iso
from src.domain.models import (
    Candidate,
    ConfirmationStatus,
    ConversationState,
    ConversationTurn,
    CorrectionRecord,
    FieldAssessment,
    FieldName,
    PendingProposal,
    VerificationSession,
    VerificationStatus,
)


class CandidateRepository:
    """Thread-safe local SQLite repository for AVA verification workflows."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            initialize_database(conn)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> Candidate:
        return Candidate(
            candidate_id=row["candidate_id"],
            full_name=row["full_name"],
            email=row["email"],
            phone=row["phone"],
            address=row["address"],
            needs_reconfirm=bool(row["needs_reconfirm"]),
            verification_status=VerificationStatus(row["verification_status"]),
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _serialize_assessments(assessments: dict[FieldName, FieldAssessment]) -> str:
        payload = {field.value: assessment.model_dump(mode="json") for field, assessment in assessments.items()}
        return json.dumps(payload)

    @staticmethod
    def _deserialize_assessments(raw_json: str) -> dict[FieldName, FieldAssessment]:
        data = json.loads(raw_json)
        return {
            FieldName(key): FieldAssessment.model_validate(val)
            for key, val in data.items()
        }

    def list_candidates(self) -> list[Candidate]:
        """Return all candidate profiles ordered by candidate_id."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM candidates ORDER BY candidate_id ASC").fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def get_candidate(self, candidate_id: int) -> Optional[Candidate]:
        """Fetch a single candidate by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return self._row_to_candidate(row) if row else None

    def update_verification_status(
        self,
        candidate_id: int,
        status: VerificationStatus,
        clear_reconfirm: bool = False,
    ) -> None:
        """Update overall candidate verification status."""
        now = utc_now_iso()
        with self._connect() as conn:
            if clear_reconfirm:
                conn.execute(
                    """
                    UPDATE candidates
                    SET verification_status = ?, needs_reconfirm = 0, updated_at = ?
                    WHERE candidate_id = ?
                    """,
                    (status.value, now, candidate_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE candidates
                    SET verification_status = ?, updated_at = ?
                    WHERE candidate_id = ?
                    """,
                    (status.value, now, candidate_id),
                )
            conn.commit()

    @staticmethod
    def _serialize_proposals(proposals: list[PendingProposal]) -> str:
        return json.dumps([p.model_dump(mode="json") for p in proposals])

    @staticmethod
    def _deserialize_proposals(raw_json: Optional[str]) -> list[PendingProposal]:
        if not raw_json:
            return []
        return [PendingProposal.model_validate(item) for item in json.loads(raw_json)]

    def save_session(self, session: VerificationSession) -> None:
        """Insert or update verification session state for resumption."""
        serialized = self._serialize_assessments(session.field_assessments)
        serialized_proposals = self._serialize_proposals(session.pending_proposals)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verification_sessions (
                    session_id, candidate_id, current_state, active_field,
                    pending_field, pending_value, pending_proposals_json, field_statuses_json,
                    started_at, updated_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    current_state = excluded.current_state,
                    active_field = excluded.active_field,
                    pending_field = excluded.pending_field,
                    pending_value = excluded.pending_value,
                    pending_proposals_json = excluded.pending_proposals_json,
                    field_statuses_json = excluded.field_statuses_json,
                    updated_at = excluded.updated_at,
                    completed_at = excluded.completed_at
                """,
                (
                    session.session_id,
                    session.candidate_id,
                    session.current_state.value,
                    session.active_field.value if session.active_field else None,
                    session.pending_field.value if session.pending_field else None,
                    session.pending_value,
                    serialized_proposals,
                    serialized,
                    session.started_at,
                    session.updated_at,
                    session.completed_at,
                ),
            )
            conn.commit()

    def get_session(self, session_id: str) -> Optional[VerificationSession]:
        """Load a specific verification session by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM verification_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._row_to_session(row) if row else None

    def get_latest_session_for_candidate(self, candidate_id: int) -> Optional[VerificationSession]:
        """Return the most recent verification session for a candidate."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM verification_sessions
                WHERE candidate_id = ?
                ORDER BY updated_at DESC, rowid DESC
                LIMIT 1
                """,
                (candidate_id,),
            ).fetchone()
        return self._row_to_session(row) if row else None

    def _row_to_session(self, row: sqlite3.Row) -> VerificationSession:
        proposals_json = row["pending_proposals_json"] if "pending_proposals_json" in row.keys() else "[]"
        return VerificationSession(
            session_id=row["session_id"],
            candidate_id=row["candidate_id"],
            current_state=ConversationState(row["current_state"]),
            active_field=FieldName(row["active_field"]) if row["active_field"] else None,
            pending_field=FieldName(row["pending_field"]) if row["pending_field"] else None,
            pending_value=row["pending_value"],
            pending_proposals=self._deserialize_proposals(proposals_json),
            field_assessments=self._deserialize_assessments(row["field_statuses_json"]),
            started_at=row["started_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    def append_turn(self, turn: ConversationTurn) -> None:
        """Persist a single conversation turn."""
        created_at = turn.created_at or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (session_id, speaker, message, state_after, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (turn.session_id, turn.speaker, turn.message, turn.state_after.value, created_at),
            )
            conn.commit()

    def get_turns(self, session_id: str, limit: Optional[int] = None) -> list[ConversationTurn]:
        """Fetch conversation turns in chronological order."""
        with self._connect() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM conversation_turns
                        WHERE session_id = ?
                        ORDER BY turn_id DESC
                        LIMIT ?
                    ) sub
                    ORDER BY turn_id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM conversation_turns
                    WHERE session_id = ?
                    ORDER BY turn_id ASC
                    """,
                    (session_id,),
                ).fetchall()
        return [
            ConversationTurn(
                turn_id=r["turn_id"],
                session_id=r["session_id"],
                speaker=r["speaker"],
                message=r["message"],
                state_after=ConversationState(r["state_after"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def apply_confirmed_update(
        self,
        candidate_id: int,
        session_id: str,
        field_name: FieldName,
        new_value: str,
    ) -> Candidate:
        """Atomically update a candidate field and append CONFIRMED audit entry.

        This is the ONLY method permitted to mutate candidate profile fields.
        """
        allowed_columns = {
            FieldName.FULL_NAME: "full_name",
            FieldName.EMAIL: "email",
            FieldName.PHONE: "phone",
            FieldName.ADDRESS: "address",
        }
        column = allowed_columns[field_name]
        now = utc_now_iso()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Candidate {candidate_id} not found")

            previous_value = row[column]
            conn.execute(
                f"UPDATE candidates SET {column} = ?, updated_at = ? WHERE candidate_id = ?",
                (new_value, now, candidate_id),
            )
            conn.execute(
                """
                INSERT INTO correction_history (
                    candidate_id, session_id, field_name,
                    previous_value, updated_value, confirmation_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    session_id,
                    field_name.value,
                    previous_value,
                    new_value,
                    ConfirmationStatus.CONFIRMED.value,
                    now,
                ),
            )
            conn.commit()
            updated_row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return self._row_to_candidate(updated_row)

    def record_rejected_proposal(
        self,
        candidate_id: int,
        session_id: str,
        field_name: FieldName,
        previous_value: Optional[str],
        proposed_value: str,
    ) -> None:
        """Record a rejected correction attempt without altering candidate record."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO correction_history (
                    candidate_id, session_id, field_name,
                    previous_value, updated_value, confirmation_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    session_id,
                    field_name.value,
                    previous_value,
                    proposed_value,
                    ConfirmationStatus.REJECTED.value,
                    now,
                ),
            )
            conn.commit()

    def get_correction_history(self, candidate_id: int) -> list[CorrectionRecord]:
        """Return audit history for a candidate ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM correction_history
                WHERE candidate_id = ?
                ORDER BY history_id DESC
                """,
                (candidate_id,),
            ).fetchall()
        return [
            CorrectionRecord(
                history_id=r["history_id"],
                candidate_id=r["candidate_id"],
                session_id=r["session_id"],
                field_name=FieldName(r["field_name"]),
                previous_value=r["previous_value"],
                updated_value=r["updated_value"],
                confirmation_status=ConfirmationStatus(r["confirmation_status"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def reset_candidate_demo(self, candidate_id: int) -> Optional[Candidate]:
        """Restore a seeded candidate back to original demo state and clear sessions/history."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM verification_sessions WHERE candidate_id = ?",
                (candidate_id,),
            )
            conn.execute(
                "DELETE FROM correction_history WHERE candidate_id = ?",
                (candidate_id,),
            )
            if 1 <= candidate_id <= len(SEED_CANDIDATES):
                seed = SEED_CANDIDATES[candidate_id - 1]
                conn.execute(
                    """
                    UPDATE candidates
                    SET full_name = ?, email = ?, phone = ?, address = ?,
                        needs_reconfirm = ?, verification_status = ?, updated_at = ?
                    WHERE candidate_id = ?
                    """,
                    (
                        seed["full_name"],
                        seed["email"],
                        seed["phone"],
                        seed["address"],
                        seed["needs_reconfirm"],
                        seed["verification_status"],
                        utc_now_iso(),
                        candidate_id,
                    ),
                )
            conn.commit()
        return self.get_candidate(candidate_id)
