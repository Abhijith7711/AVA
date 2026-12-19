"""SQLite DDL schema and deterministic seed candidate profiles."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS candidates (
        candidate_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name           TEXT,
        email               TEXT,
        phone               TEXT,
        address             TEXT,
        needs_reconfirm     INTEGER NOT NULL DEFAULT 0,
        verification_status TEXT NOT NULL DEFAULT 'PENDING',
        updated_at          TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_sessions (
        session_id            TEXT PRIMARY KEY,
        candidate_id          INTEGER NOT NULL,
        current_state         TEXT NOT NULL,
        active_field          TEXT,
        pending_field         TEXT,
        pending_value         TEXT,
        pending_proposals_json TEXT NOT NULL DEFAULT '[]',
        field_statuses_json   TEXT NOT NULL,
        started_at            TEXT NOT NULL,
        updated_at            TEXT NOT NULL,
        completed_at          TEXT,
        FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS correction_history (
        history_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_id         INTEGER NOT NULL,
        session_id           TEXT NOT NULL,
        field_name           TEXT NOT NULL,
        previous_value       TEXT,
        updated_value        TEXT,
        confirmation_status  TEXT NOT NULL,
        created_at           TEXT NOT NULL,
        FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE,
        FOREIGN KEY (session_id) REFERENCES verification_sessions(session_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS conversation_turns (
        turn_id              INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id           TEXT NOT NULL,
        speaker              TEXT NOT NULL,
        message              TEXT NOT NULL,
        state_after          TEXT NOT NULL,
        created_at           TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES verification_sessions(session_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sessions_candidate_updated
    ON verification_sessions (candidate_id, updated_at DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_history_candidate_created
    ON correction_history (candidate_id, created_at DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_turns_session_id
    ON conversation_turns (session_id, turn_id ASC);
    """,
)

SEED_CANDIDATES: tuple[dict[str, object], ...] = (
    {
        "full_name": "Rahul",
        "email": "hiii",
        "phone": "98765432101",
        "address": "Kochi",
        "needs_reconfirm": 0,
        "verification_status": "PENDING",
    },
    {
        "full_name": "Ananya",
        "email": "ananya@gmail.com",
        "phone": "+91 9847012345",
        "address": "Flat 4B, Skyline Apartments, MG Road, Kochi, Kerala 682016",
        "needs_reconfirm": 0,
        "verification_status": "PENDING",
    },
    {
        "full_name": "Vikram",
        "email": "",
        "phone": "9895011223",
        "address": "MG Road, Ernakulam",
        "needs_reconfirm": 1,
        "verification_status": "PENDING",
    },
    {
        "full_name": "Meera",
        "email": "meera.k@company",
        "phone": "",
        "address": "House 12, Seaport Airport Road, Kakkanad, Kochi 682030",
        "needs_reconfirm": 0,
        "verification_status": "PENDING",
    },
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def initialize_database(conn: sqlite3.Connection) -> None:
    """Create tables/indexes if absent, apply safe migrations, and seed sample candidates."""
    for stmt in DDL_STATEMENTS:
        conn.execute(stmt)

    # Migrate existing verification_sessions tables if needed
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(verification_sessions)").fetchall()}
    if "pending_proposals_json" not in cols:
        conn.execute(
            "ALTER TABLE verification_sessions ADD COLUMN pending_proposals_json TEXT NOT NULL DEFAULT '[]';"
        )

    row = conn.execute("SELECT COUNT(*) AS cnt FROM candidates").fetchone()
    if row["cnt"] == 0:
        now = utc_now_iso()
        for item in SEED_CANDIDATES:
            conn.execute(
                """
                INSERT INTO candidates (
                    full_name, email, phone, address,
                    needs_reconfirm, verification_status, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["full_name"],
                    item["email"],
                    item["phone"],
                    item["address"],
                    item["needs_reconfirm"],
                    item["verification_status"],
                    now,
                ),
            )
    conn.commit()
