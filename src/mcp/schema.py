"""Structured Model Context Protocol (MCP) message schema for inter-agent communication."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MCPMessageType(str, Enum):
    """Canonical MCP message types exchanged between RAG agents."""

    INGEST_REQUEST = "INGEST_REQUEST"
    INGEST_RESULT = "INGEST_RESULT"
    INDEX_REQUEST = "INDEX_REQUEST"
    INDEX_RESULT = "INDEX_RESULT"
    RETRIEVAL_REQUEST = "RETRIEVAL_REQUEST"
    RETRIEVAL_RESULT = "RETRIEVAL_RESULT"
    CONTEXT_RESPONSE = "CONTEXT_RESPONSE"
    LLM_REQUEST = "LLM_REQUEST"
    LLM_RESPONSE = "LLM_RESPONSE"
    ERROR = "ERROR"


@dataclass
class MCPMessage:
    """Structured MCP context object passed between agents via the MCPMessageBus.

    Matches the required schema:
    {
        "sender": "RetrievalAgent",
        "receiver": "LLMResponseAgent",
        "type": "CONTEXT_RESPONSE",
        "trace_id": "abc-123",
        "payload": { ... }
    }
    """

    sender: str
    receiver: str
    type: str | MCPMessageType
    payload: dict[str, Any] = field(default_factory=dict)
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if isinstance(self.type, MCPMessageType):
            self.type = self.type.value
        if not self.sender or not self.receiver:
            raise ValueError("MCPMessage requires non-empty 'sender' and 'receiver'.")
        if not self.type:
            raise ValueError("MCPMessage requires a non-empty 'type'.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    def to_protocol_dict(self) -> dict[str, Any]:
        """Return the compact core MCP envelope (sender, receiver, type, trace_id, payload)."""
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "type": self.type,
            "trace_id": self.trace_id,
            "payload": self.payload,
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize message to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MCPMessage:
        """Construct an MCPMessage from a dictionary."""
        return cls(
            sender=data["sender"],
            receiver=data["receiver"],
            type=data["type"],
            payload=data.get("payload", {}),
            trace_id=data.get("trace_id") or str(uuid.uuid4()),
            message_id=data.get("message_id") or uuid.uuid4().hex[:12],
            timestamp=data.get("timestamp")
            or datetime.now(timezone.utc).isoformat(),
        )
