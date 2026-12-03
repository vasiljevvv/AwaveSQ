from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from awavesq.application.agent.project_tools import create_project_summary_tool
from awavesq.application.project_session import ActiveProjectSession
from awavesq.domain.project import Project


def test_active_project_session_starts_empty_and_updates() -> None:
    session = ActiveProjectSession()

    assert asyncio.run(session.get_active_project()) is None

    project = Project(name="Session")
    session.set_active_project(project)

    assert asyncio.run(session.get_active_project()) is project

    session.set_active_project(None)
    assert asyncio.run(session.get_active_project()) is None


def test_active_project_session_rejects_invalid_values() -> None:
    with pytest.raises(TypeError, match="Project or None"):
        ActiveProjectSession("not a project")  # type: ignore[arg-type]

    session = ActiveProjectSession()
    with pytest.raises(TypeError, match="Project or None"):
        session.set_active_project(object())  # type: ignore[arg-type]


def test_active_project_session_replacement_is_thread_safe() -> None:
    session = ActiveProjectSession()
    projects = [Project(name=f"Project {index}") for index in range(50)]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(session.set_active_project, projects))

    active = asyncio.run(session.get_active_project())
    assert active in projects


def test_active_project_session_supplies_project_summary_tool() -> None:
    project = Project(name="Session-backed assistant context")
    session = ActiveProjectSession(project)
    tool = create_project_summary_tool(session)

    result = asyncio.run(tool.handler({}))

    assert result["available"] is True
    assert result["project"]["name"] == project.name
    assert tool.local_only is True
