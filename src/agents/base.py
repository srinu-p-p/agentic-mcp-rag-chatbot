"""Base agent abstraction connected to the MCPMessageBus."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.mcp.bus import MCPMessageBus
from src.mcp.schema import MCPMessage, MCPMessageType


class BaseAgent(ABC):
    """Base class for all MCP-connected RAG agents."""

    def __init__(self, name: str, bus: MCPMessageBus) -> None:
        self.name = name
        self.bus = bus
        self.bus.register_agent(self.name, self.handle_message)

    def send(
        self,
        receiver: str,
        msg_type: str | MCPMessageType,
        payload: dict[str, Any],
        trace_id: str,
    ) -> MCPMessage | None:
        """Construct and publish an MCPMessage to another agent."""
        message = MCPMessage(
            sender=self.name,
            receiver=receiver,
            type=msg_type,
            payload=payload,
            trace_id=trace_id,
        )
        return self.bus.publish(message)

    def reply(
        self,
        incoming: MCPMessage,
        msg_type: str | MCPMessageType,
        payload: dict[str, Any],
        receiver: str | None = None,
    ) -> MCPMessage:
        """Create a structured reply MCPMessage preserving trace_id."""
        return MCPMessage(
            sender=self.name,
            receiver=receiver or incoming.sender,
            type=msg_type,
            payload=payload,
            trace_id=incoming.trace_id,
        )

    @abstractmethod
    def handle_message(self, message: MCPMessage) -> MCPMessage | None:
        """Process an incoming MCPMessage and optionally return a reply."""
