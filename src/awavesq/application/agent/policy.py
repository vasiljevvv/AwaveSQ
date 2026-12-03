"""User-selected AI operating modes and least-privilege tool capabilities."""
from __future__ import annotations

from enum import StrEnum


class AgentMode(StrEnum):
    """Operating authority selected explicitly by the user, never by the model."""

    OBSERVER = "observer"
    ADVISOR = "advisor"
    EXECUTOR = "executor"


class ToolAccess(StrEnum):
    """Minimum user-selected mode required to invoke an application tool."""

    READ = "read"
    PROPOSE = "propose"
    DEVICE_WRITE = "device_write"


def mode_allows(mode: AgentMode, access: ToolAccess) -> bool:
    """Return whether a selected mode grants the requested tool capability."""
    if not isinstance(mode, AgentMode):
        raise TypeError("mode must be an AgentMode.")
    if not isinstance(access, ToolAccess):
        raise TypeError("access must be a ToolAccess.")
    if access is ToolAccess.READ:
        return True
    if access is ToolAccess.PROPOSE:
        return mode in {AgentMode.ADVISOR, AgentMode.EXECUTOR}
    return mode is AgentMode.EXECUTOR
