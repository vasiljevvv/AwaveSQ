"""SQLite persistence for privacy-minimized assistant tool audit events."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import os
from pathlib import Path
import re
import sqlite3

from awavesq.application.agent.tool_executor import ToolAuditEvent

_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_MAX_RECORDS = 50_000


def default_tool_audit_path() -> Path:
    """Return a per-user Windows LocalAppData path; never use the project folder."""
    root = os.environ.get("LOCALAPPDATA")
    if not root:
        raise RuntimeError("LOCALAPPDATA is unavailable; cannot locate private audit storage.")
    return Path(root) / "AwaveSQ" / "assistant-audit.sqlite3"


class SQLiteToolAuditSink:
    """Append bounded audit metadata; raw tool arguments are never stored."""

    def __init__(
        self, path: str | Path, *, max_records: int = _DEFAULT_MAX_RECORDS
    ) -> None:
        if isinstance(max_records, bool) or not isinstance(max_records, int):
            raise TypeError("max_records must be an integer.")
        if not 100 <= max_records <= 1_000_000:
            raise ValueError("max_records must be in the range 100..1000000.")
        self._path = Path(path)
        self._max_records = max_records

    async def append(self, event: ToolAuditEvent) -> None:
        self._validate_event(event)
        await asyncio.to_thread(self._append_sync, event)

    @staticmethod
    def _validate_event(event: ToolAuditEvent) -> None:
        if not isinstance(event, ToolAuditEvent):
            raise TypeError("event must be a ToolAuditEvent.")
        for name in ("event_type", "tool_name", "call_id", "details"):
            value = getattr(event, name)
            if not isinstance(value, str) or len(value) > 256:
                raise ValueError(f"{name} must be a string of at most 256 characters.")
        if not event.event_type or not event.tool_name or not event.call_id:
            raise ValueError("Audit event identifiers must not be empty.")
        if not isinstance(event.arguments_sha256, str) or not _DIGEST_PATTERN.fullmatch(
            event.arguments_sha256
        ):
            raise ValueError("arguments_sha256 must be a lowercase SHA-256 digest.")
        if not isinstance(event.occurred_at, datetime):
            raise TypeError("occurred_at must be a datetime.")
        if event.occurred_at.tzinfo is None or event.occurred_at.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware.")

    def _append_sync(self, event: ToolAuditEvent) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = event.occurred_at.astimezone(UTC).isoformat()
        with sqlite3.connect(self._path, timeout=10.0) as connection:
            connection.execute("PRAGMA busy_timeout = 10000")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    arguments_sha256 TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    details TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO tool_audit (
                    event_type, tool_name, call_id, arguments_sha256, occurred_at, details
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_type,
                    event.tool_name,
                    event.call_id,
                    event.arguments_sha256,
                    timestamp,
                    event.details,
                ),
            )
            connection.execute(
                """
                DELETE FROM tool_audit
                WHERE id IN (
                    SELECT id FROM tool_audit
                    ORDER BY id DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self._max_records,),
            )
            connection.commit()
