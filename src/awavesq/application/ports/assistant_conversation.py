"""Application-facing port for a local or explicitly consented cloud AI turn."""
from __future__ import annotations

from typing import Protocol

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.ports.ai_model import ModelMessage


class AssistantConversationPort(Protocol):
    """Run one conversation turn without exposing provider SDK details to the UI."""

    async def send(
        self,
        messages: tuple[ModelMessage, ...],
        *,
        mode: AgentMode,
        allow_cloud: bool,
    ) -> AssistantTurnResult:
        """Use local inference when allow_cloud is false; otherwise require consent."""
        ...
