from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import sqlite3

import pytest

from awavesq.application.agent.tool_executor import ToolAuditEvent
from awavesq.infrastructure.sqlite_tool_audit import SQLiteToolAuditSink


def _event(index: int, details: str = "validated") -> ToolAuditEvent:
    return ToolAuditEvent(
        event_type="tool_requested",
        tool_name="get_project_summary",
        call_id=f"call-{index}",
        arguments_sha256="a" * 64,
        occurred_at=datetime.now(UTC),
        details=details,
    )


def test_sqlite_audit_sink_persists_metadata_only(tmp_path) -> None:
    path = tmp_path / "private" / "audit.sqlite3"
    sink = SQLiteToolAuditSink(path)

    asyncio.run(sink.append(_event(1)))

    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT event_type, tool_name, call_id, arguments_sha256, details "
            "FROM tool_audit"
        ).fetchone()

    assert row == (
        "tool_requested",
        "get_project_summary",
        "call-1",
        "a" * 64,
        "validated",
    )
    with sqlite3.connect(path) as connection:
        columns = {item[1] for item in connection.execute("PRAGMA table_info(tool_audit)")}
    assert "arguments" not in columns


def test_sqlite_audit_sink_bounds_retained_records(tmp_path) -> None:
    path = tmp_path / "audit.sqlite3"
    sink = SQLiteToolAuditSink(path, max_records=100)

    async def write_events() -> None:
        for index in range(125):
            await sink.append(_event(index))

    asyncio.run(write_events())

    with sqlite3.connect(path) as connection:
        count, first_id, last_id = connection.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM tool_audit"
        ).fetchone()

    assert count == 100
    assert first_id == 26
    assert last_id == 125


def test_sqlite_audit_sink_rejects_invalid_digest_and_naive_time(tmp_path) -> None:
    sink = SQLiteToolAuditSink(tmp_path / "audit.sqlite3")
    invalid_digest = ToolAuditEvent(
        "tool_requested",
        "tool",
        "call",
        "not-a-digest",
        datetime.now(UTC),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        asyncio.run(sink.append(invalid_digest))

    naive_time = ToolAuditEvent(
        "tool_requested",
        "tool",
        "call",
        "a" * 64,
        datetime.now(),
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        asyncio.run(sink.append(naive_time))


def test_sqlite_audit_sink_validates_retention_limit(tmp_path) -> None:
    with pytest.raises(ValueError, match="100..1000000"):
        SQLiteToolAuditSink(tmp_path / "audit.sqlite3", max_records=10)
