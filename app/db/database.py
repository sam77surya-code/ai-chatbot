"""SQLite persistence layer for sessions, interaction logs, feedback, and support tickets."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DatabaseManager:
    """Manages SQLite schema initialization, session state, and interaction logs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not already exist."""
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_name TEXT NOT NULL DEFAULT 'Guest',
                    active_intent TEXT,
                    active_category TEXT,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interaction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    preprocessed_tokens TEXT NOT NULL DEFAULT '',
                    detected_intent TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'General',
                    confidence REAL NOT NULL,
                    nlp_engine TEXT NOT NULL,
                    context_applied INTEGER NOT NULL DEFAULT 0,
                    extracted_entities_json TEXT NOT NULL DEFAULT '{}',
                    bot_response TEXT NOT NULL,
                    response_time_ms REAL NOT NULL,
                    feedback INTEGER,
                    feedback_comment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    customer_email TEXT NOT NULL,
                    order_id TEXT,
                    subject TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_logs_session_created
                    ON interaction_logs(session_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_logs_intent
                    ON interaction_logs(detected_intent);
                """
            )

    def ensure_session(self, session_id: Optional[str], user_name: str = "Guest") -> dict[str, Any]:
        """Fetch an existing chat session or create a new one."""
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?", (sid,)
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO chat_sessions (
                        session_id, user_name, active_intent, active_category,
                        context_json, created_at, updated_at
                    ) VALUES (?, ?, NULL, NULL, '{}', ?, ?)
                    """,
                    (sid, user_name or "Guest", now, now),
                )
                return {
                    "session_id": sid,
                    "user_name": user_name or "Guest",
                    "active_intent": None,
                    "active_category": None,
                    "context": {},
                    "created_at": now,
                    "updated_at": now,
                }
            return {
                "session_id": row["session_id"],
                "user_name": row["user_name"],
                "active_intent": row["active_intent"],
                "active_category": row["active_category"],
                "context": json.loads(row["context_json"] or "{}"),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def update_session_context(
        self,
        session_id: str,
        active_intent: Optional[str],
        active_category: Optional[str],
        context: dict[str, Any],
    ) -> None:
        """Persist updated conversational state for multi-turn context."""
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE chat_sessions
                SET active_intent = ?, active_category = ?, context_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (active_intent, active_category, json.dumps(context), now, session_id),
            )

    def reset_session_context(self, session_id: str) -> None:
        """Clear conversational memory for a session while preserving historical logs."""
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE chat_sessions
                SET active_intent = NULL, active_category = NULL, context_json = '{}', updated_at = ?
                WHERE session_id = ?
                """,
                (now, session_id),
            )

    def log_interaction(
        self,
        *,
        session_id: str,
        user_message: str,
        preprocessed_tokens: str,
        detected_intent: str,
        category: str,
        confidence: float,
        nlp_engine: str,
        context_applied: bool,
        extracted_entities: dict[str, Any],
        bot_response: str,
        response_time_ms: float,
    ) -> int:
        """Insert a single user-bot turn into interaction_logs and return its ID."""
        now = _utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO interaction_logs (
                    session_id, user_message, preprocessed_tokens, detected_intent,
                    category, confidence, nlp_engine, context_applied,
                    extracted_entities_json, bot_response, response_time_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_message,
                    preprocessed_tokens,
                    detected_intent,
                    category,
                    round(float(confidence), 4),
                    nlp_engine,
                    1 if context_applied else 0,
                    json.dumps(extracted_entities),
                    bot_response,
                    round(float(response_time_ms), 2),
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def _format_log_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "user_message": row["user_message"],
            "preprocessed_tokens": row["preprocessed_tokens"],
            "detected_intent": row["detected_intent"],
            "category": row["category"],
            "confidence": row["confidence"],
            "nlp_engine": row["nlp_engine"],
            "context_applied": bool(row["context_applied"]),
            "extracted_entities": json.loads(row["extracted_entities_json"] or "{}"),
            "bot_response": row["bot_response"],
            "response_time_ms": row["response_time_ms"],
            "feedback": row["feedback"],
            "feedback_comment": row["feedback_comment"],
            "created_at": row["created_at"],
        }

    def get_session_history(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return chronological interaction turns for a session."""
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM interaction_logs
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [self._format_log_row(r) for r in rows]

    def get_interaction_logs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        intent: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated interaction logs and total matching count."""
        clauses: list[str] = []
        params: list[Any] = []
        if intent:
            clauses.append("detected_intent = ?")
            params.append(intent)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM interaction_logs {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM interaction_logs
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            return [self._format_log_row(r) for r in rows], int(total)

    def update_feedback(
        self, log_id: int, rating: int, comment: Optional[str] = None
    ) -> bool:
        """Record user feedback (1 or -1) for a specific log entry."""
        if rating not in (1, -1):
            raise ValueError("rating must be 1 or -1")
        with self._connection() as conn:
            cursor = conn.execute(
                """
                UPDATE interaction_logs
                SET feedback = ?, feedback_comment = ?
                WHERE id = ?
                """,
                (rating, comment, log_id),
            )
            return cursor.rowcount > 0

    def create_ticket(
        self,
        *,
        session_id: str,
        customer_email: str,
        order_id: Optional[str],
        subject: str,
        summary: str,
    ) -> dict[str, Any]:
        """Create and persist a human support escalation ticket."""
        self.ensure_session(session_id)
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO support_tickets (
                    ticket_id, session_id, customer_email, order_id,
                    subject, summary, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (ticket_id, session_id, customer_email, order_id, subject, summary, now),
            )
        return {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "customer_email": customer_email,
            "order_id": order_id,
            "subject": subject,
            "summary": summary,
            "status": "OPEN",
            "created_at": now,
        }

    def get_tickets(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent support tickets."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM support_tickets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_analytics_summary(self) -> dict[str, Any]:
        """Compute aggregate KPIs and intent breakdown from SQLite logs."""
        with self._connection() as conn:
            summary_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_interactions,
                    COUNT(DISTINCT session_id) AS unique_sessions,
                    COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                    COALESCE(AVG(response_time_ms), 0.0) AS avg_latency_ms,
                    SUM(CASE WHEN context_applied = 1 THEN 1 ELSE 0 END) AS contextual_turns,
                    SUM(CASE WHEN feedback = 1 THEN 1 ELSE 0 END) AS positive_feedback,
                    SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END) AS negative_feedback
                FROM interaction_logs
                """
            ).fetchone()

            top_intents_rows = conn.execute(
                """
                SELECT detected_intent AS intent, category, COUNT(*) AS count,
                       ROUND(AVG(confidence), 3) AS avg_confidence
                FROM interaction_logs
                GROUP BY detected_intent, category
                ORDER BY count DESC
                LIMIT 10
                """
            ).fetchall()

            engine_rows = conn.execute(
                """
                SELECT nlp_engine, COUNT(*) AS count
                FROM interaction_logs
                GROUP BY nlp_engine
                """
            ).fetchall()

            ticket_count = conn.execute(
                "SELECT COUNT(*) FROM support_tickets"
            ).fetchone()[0]

        pos = int(summary_row["positive_feedback"] or 0)
        neg = int(summary_row["negative_feedback"] or 0)
        rated_total = pos + neg
        satisfaction_rate = round((pos / rated_total) * 100, 1) if rated_total > 0 else None

        return {
            "total_interactions": int(summary_row["total_interactions"] or 0),
            "unique_sessions": int(summary_row["unique_sessions"] or 0),
            "avg_confidence": round(float(summary_row["avg_confidence"] or 0.0), 4),
            "avg_latency_ms": round(float(summary_row["avg_latency_ms"] or 0.0), 2),
            "contextual_turns": int(summary_row["contextual_turns"] or 0),
            "positive_feedback": pos,
            "negative_feedback": neg,
            "satisfaction_rate_pct": satisfaction_rate,
            "total_tickets": int(ticket_count),
            "top_intents": [dict(r) for r in top_intents_rows],
            "engine_breakdown": [dict(r) for r in engine_rows],
        }
