"""LLMResponseAgent: constructs grounded RAG prompts and generates answers via MCP."""

from __future__ import annotations

from src.agents.base import BaseAgent
from src.llm.provider import BaseLLMProvider, ExtractiveFallbackProvider
from src.mcp.bus import MCPMessageBus
from src.mcp.schema import MCPMessage, MCPMessageType


class LLMResponseAgent(BaseAgent):
    """Agent responsible for prompt construction and LLM answer generation."""

    def __init__(
        self,
        bus: MCPMessageBus,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.llm_provider: BaseLLMProvider = llm_provider or ExtractiveFallbackProvider()
        super().__init__(name="LLMResponseAgent", bus=bus)

    def set_provider(self, llm_provider: BaseLLMProvider) -> None:
        """Hot-swap the underlying LLM provider."""
        self.llm_provider = llm_provider

    def handle_message(self, message: MCPMessage) -> MCPMessage | None:
        valid_types = {
            MCPMessageType.CONTEXT_RESPONSE.value,
            MCPMessageType.RETRIEVAL_RESULT.value,
            MCPMessageType.LLM_REQUEST.value,
        }
        if message.type not in valid_types:
            return self.reply(
                message,
                MCPMessageType.ERROR,
                {"error": f"LLMResponseAgent cannot handle '{message.type}'"},
            )

        query = message.payload.get("query", "")
        history = message.payload.get("history", [])
        raw_chunks = message.payload.get("top_chunks") or []
        if not raw_chunks and message.payload.get("retrieved_context"):
            raw_chunks = [
                {"source": "context", "location": f"snippet {i}", "text": str(txt)}
                for i, txt in enumerate(message.payload["retrieved_context"], start=1)
            ]

        answer = self.llm_provider.generate(
            query=query,
            context_chunks=raw_chunks,
            history=history,
        )

        reply_receiver = message.payload.get("reply_to") or message.sender
        return self.reply(
            message,
            MCPMessageType.LLM_RESPONSE,
            {
                "query": query,
                "answer": answer,
                "sources": raw_chunks,
                "provider": self.llm_provider.provider_name,
                "model": getattr(self.llm_provider, "model_name", self.llm_provider.provider_name),
            },
            receiver=reply_receiver,
        )
