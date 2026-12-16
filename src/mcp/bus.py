"""In-memory MCP Message Bus supporting point-to-point routing, pub/sub, and trace logs."""

from __future__ import annotations

from collections import defaultdict
from threading import RLock
from typing import Callable

from src.mcp.schema import MCPMessage, MCPMessageType

MessageHandler = Callable[[MCPMessage], MCPMessage | None]
SubscriberCallback = Callable[[MCPMessage], None]


class MCPMessageBus:
    """In-memory Model Context Protocol message router and trace store."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._handlers: dict[str, MessageHandler] = {}
        self._subscribers: dict[str, list[SubscriberCallback]] = defaultdict(list)
        self._wildcard_subscribers: list[SubscriberCallback] = []
        self._traces: dict[str, list[MCPMessage]] = defaultdict(list)
        self._history: list[MCPMessage] = []
        self._recorded_ids: set[str] = set()

    def register_agent(self, agent_name: str, handler: MessageHandler) -> None:
        """Register an agent handler to receive direct MCP messages."""
        with self._lock:
            self._handlers[agent_name] = handler

    def unregister_agent(self, agent_name: str) -> None:
        """Remove a registered agent handler."""
        with self._lock:
            self._handlers.pop(agent_name, None)

    def registered_agents(self) -> list[str]:
        """Return currently registered agent names."""
        with self._lock:
            return list(self._handlers.keys())

    def subscribe(
        self, message_type: str | MCPMessageType | None, callback: SubscriberCallback
    ) -> None:
        """Subscribe a listener to a specific message type, or all messages when None."""
        with self._lock:
            if message_type is None:
                self._wildcard_subscribers.append(callback)
            else:
                key = (
                    message_type.value
                    if isinstance(message_type, MCPMessageType)
                    else message_type
                )
                self._subscribers[key].append(callback)

    def _record(self, message: MCPMessage) -> list[SubscriberCallback]:
        """Record a message once and return matching listeners."""
        with self._lock:
            if message.message_id in self._recorded_ids:
                return []
            self._recorded_ids.add(message.message_id)
            self._traces[message.trace_id].append(message)
            self._history.append(message)
            return list(self._wildcard_subscribers) + list(
                self._subscribers.get(message.type, [])
            )

    def publish(self, message: MCPMessage) -> MCPMessage | None:
        """Record an MCP message, notify pub/sub listeners, and dispatch to receiver.

        Returns the receiver's direct reply MCPMessage if any.
        """
        listeners = self._record(message)
        with self._lock:
            handler = self._handlers.get(message.receiver)

        for callback in listeners:
            callback(message)

        if handler is None:
            raise KeyError(
                f"No agent registered on MCPMessageBus for receiver '{message.receiver}'."
            )

        reply = handler(message)
        if reply is not None:
            reply_listeners = self._record(reply)
            for callback in reply_listeners:
                callback(reply)
        return reply

    def get_trace(self, trace_id: str) -> list[MCPMessage]:
        """Return all MCP messages recorded for a specific trace_id in chronological order."""
        with self._lock:
            return list(self._traces.get(trace_id, []))

    def get_all_messages(self) -> list[MCPMessage]:
        """Return the full bus message history."""
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        """Clear recorded traces and message history."""
        with self._lock:
            self._traces.clear()
            self._history.clear()
            self._recorded_ids.clear()
