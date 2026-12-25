"""SQLite-backed workflow session and preview state store.

Persists runs, mid-run clarification pauses/resumes, preview snapshots, and
timeline events in ``<data_dir>/state.db`` so state survives across multi-turn
refinements and application restarts without external services.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from app.agent.models import (
    ClarificationRequest,
    PreviewRecord,
    RouteMode,
    RunRecord,
    RunStatus,
    utc_now_iso,
)
from app.paths import get_state_db_path

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    status TEXT NOT NULL,
    route_mode TEXT,
    user_prompt TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS previews (
    preview_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    event_type TEXT NOT NULL,
    data_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs(updated_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_previews_run ON previews(run_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON run_events(run_id, id);
"""


class StateStore:
    """Thread-safe SQLite store for workflow runs, previews, and events."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = (db_path or get_state_db_path()).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def create_run(
        self,
        user_prompt: str,
        selected_file_ids: list[str] | None = None,
        mask_columns: dict[str, list[str]] | None = None,
        route_mode: RouteMode | None = None,
    ) -> RunRecord:
        """Create and persist a new workflow run."""
        now = utc_now_iso()
        run = RunRecord(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            created_at_utc=now,
            updated_at_utc=now,
            status=RunStatus.RUNNING,
            route_mode=route_mode,
            user_prompt=user_prompt,
            selected_file_ids=list(selected_file_ids or []),
            mask_columns=dict(mask_columns or {}),
            messages=[{"role": "user", "content": user_prompt, "timestamp_utc": now}],
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_at_utc, updated_at_utc, status,
                    route_mode, user_prompt, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.created_at_utc,
                    run.updated_at_utc,
                    run.status.value,
                    run.route_mode.value if run.route_mode else None,
                    run.user_prompt,
                    run.model_dump_json(),
                ),
            )
        return run

    def get_run(self, run_id: str) -> RunRecord | None:
        """Fetch a run by ID, or return None if not found."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return RunRecord.model_validate_json(row["payload_json"])

    def update_run(self, run: RunRecord) -> RunRecord:
        """Persist updates to an existing run record."""
        run.updated_at_utc = utc_now_iso()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE runs
                SET updated_at_utc = ?,
                    status = ?,
                    route_mode = ?,
                    user_prompt = ?,
                    payload_json = ?
                WHERE run_id = ?
                """,
                (
                    run.updated_at_utc,
                    run.status.value,
                    run.route_mode.value if run.route_mode else None,
                    run.user_prompt,
                    run.model_dump_json(),
                    run.run_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Unknown run_id: {run.run_id}")
        return run

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        """Return recent runs ordered by most recently updated."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs ORDER BY updated_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunRecord.model_validate_json(r["payload_json"]) for r in rows]

    def pause_for_clarification(
        self, run_id: str, clarification: ClarificationRequest
    ) -> RunRecord:
        """Transition a run into ``AWAITING_CLARIFICATION`` and store the question."""
        with self._lock:
            run = self._require_run(run_id)
            run.status = RunStatus.AWAITING_CLARIFICATION
            run.pending_clarification = clarification
            run.messages.append(
                {
                    "role": "assistant",
                    "type": "clarification_request",
                    "content": clarification.question,
                    "reason": clarification.reason,
                    "timestamp_utc": utc_now_iso(),
                }
            )
            self.update_run(run)
            self.append_event(
                run_id, "awaiting_clarification", clarification.model_dump(mode="json")
            )
            return run

    def record_clarification_answer(self, run_id: str, answer: str) -> RunRecord:
        """Record the user's answer and resume the run into ``RUNNING`` state."""
        cleaned = answer.strip()
        if not cleaned:
            raise ValueError("Clarification answer must not be empty")

        with self._lock:
            run = self._require_run(run_id)
            if run.status != RunStatus.AWAITING_CLARIFICATION:
                raise ValueError(
                    f"Run {run_id} is in state '{run.status.value}', not awaiting clarification"
                )
            question = (
                run.pending_clarification.question
                if run.pending_clarification is not None
                else ""
            )
            now = utc_now_iso()
            run.clarifications.append(
                {"question": question, "answer": cleaned, "answered_at_utc": now}
            )
            run.messages.append(
                {
                    "role": "user",
                    "type": "clarification_answer",
                    "content": cleaned,
                    "timestamp_utc": now,
                }
            )
            run.pending_clarification = None
            run.status = RunStatus.RUNNING
            self.update_run(run)
            self.append_event(run_id, "clarification_answered", {"answer": cleaned})
            return run

    def save_preview(self, preview: PreviewRecord) -> PreviewRecord:
        """Persist a preview snapshot and mark its run ``AWAITING_APPROVAL``."""
        with self._lock:
            run = self._require_run(preview.run_id)
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO previews (
                        preview_id, run_id, created_at_utc, payload_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        preview.preview_id,
                        preview.run_id,
                        preview.created_at_utc,
                        preview.model_dump_json(),
                    ),
                )
            run.latest_preview_id = preview.preview_id
            run.route_mode = preview.route_mode
            run.status = RunStatus.AWAITING_APPROVAL
            run.pending_clarification = None
            run.error_message = None
            self.update_run(run)
            self.append_event(
                preview.run_id,
                "preview_ready",
                {
                    "preview_id": preview.preview_id,
                    "output_rows": preview.diagnostics.output_rows,
                    "warnings_count": len(preview.diagnostics.warnings),
                },
            )
            return preview

    def get_preview(self, preview_id: str) -> PreviewRecord | None:
        """Fetch a preview snapshot by ID, or return None if not found."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM previews WHERE preview_id = ?", (preview_id,)
            ).fetchone()
        if row is None:
            return None
        return PreviewRecord.model_validate_json(row["payload_json"])

    def mark_exported(self, run_id: str, export_dir: str) -> RunRecord:
        """Mark a run as ``EXPORTED`` and record its output bundle path."""
        with self._lock:
            run = self._require_run(run_id)
            run.status = RunStatus.EXPORTED
            run.export_dir = export_dir
            self.update_run(run)
            self.append_event(run_id, "exported", {"export_dir": export_dir})
            return run

    def mark_failed(self, run_id: str, error_message: str) -> RunRecord:
        """Mark a run as ``FAILED`` with a diagnostic message."""
        with self._lock:
            run = self._require_run(run_id)
            run.status = RunStatus.FAILED
            run.error_message = error_message
            run.pending_clarification = None
            self.update_run(run)
            self.append_event(run_id, "failed", {"error": error_message})
            return run

    def append_event(
        self, run_id: str, event_type: str, data: dict[str, Any] | None = None
    ) -> None:
        """Append a structured progress or lifecycle event for a run."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_events (run_id, created_at_utc, event_type, data_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    utc_now_iso(),
                    event_type,
                    json.dumps(data or {}, default=str),
                ),
            )

    def get_events(self, run_id: str) -> list[dict[str, Any]]:
        """Return ordered lifecycle/progress events for a run."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at_utc, event_type, data_json
                FROM run_events
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at_utc": row["created_at_utc"],
                "event_type": row["event_type"],
                "data": json.loads(row["data_json"]),
            }
            for row in rows
        ]

    def _require_run(self, run_id: str) -> RunRecord:
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return run

