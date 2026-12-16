"""RetrievalAgent: handles embedding, vector indexing, and semantic retrieval via MCP."""

from __future__ import annotations

from typing import Any

from src.agents.base import BaseAgent
from src.mcp.bus import MCPMessageBus
from src.mcp.schema import MCPMessage, MCPMessageType
from src.parsers.base import DocumentChunk
from src.vectorstore.store import FAISSVectorStore


class RetrievalAgent(BaseAgent):
    """Agent managing vector embeddings, FAISS indexing, and top-k semantic search."""

    def __init__(
        self,
        bus: MCPMessageBus,
        vector_store: FAISSVectorStore,
    ) -> None:
        self.vector_store = vector_store
        super().__init__(name="RetrievalAgent", bus=bus)

    def handle_message(self, message: MCPMessage) -> MCPMessage | None:
        if message.type == MCPMessageType.INDEX_REQUEST.value:
            return self._handle_index(message)
        if message.type == MCPMessageType.RETRIEVAL_REQUEST.value:
            return self._handle_retrieval(message)
        return self.reply(
            message,
            MCPMessageType.ERROR,
            {"error": f"RetrievalAgent cannot handle '{message.type}'"},
        )

    def _handle_index(self, message: MCPMessage) -> MCPMessage:
        raw_chunks = message.payload.get("chunks", [])
        chunks: list[DocumentChunk] = []
        for item in raw_chunks:
            if isinstance(item, DocumentChunk):
                chunks.append(item)
            elif isinstance(item, dict):
                chunks.append(DocumentChunk(**item))

        added = self.vector_store.add_chunks(chunks)
        return self.reply(
            message,
            MCPMessageType.INDEX_RESULT,
            {
                "added_chunks": added,
                "total_indexed_chunks": self.vector_store.size,
                "sources": self.vector_store.get_source_stats(),
                "documents": message.payload.get("documents", []),
                "errors": message.payload.get("errors", []),
                "embedder": self.vector_store.embedder.name,
                "vector_backend": self.vector_store.backend_name,
            },
        )

    def _handle_retrieval(self, message: MCPMessage) -> MCPMessage:
        query = message.payload.get("query", "")
        top_k = int(message.payload.get("top_k", 5))
        source_filter = message.payload.get("source_filter")

        results = self.vector_store.search(
            query=query, top_k=top_k, source_filter=source_filter
        )
        chunk_dicts = [res.to_dict() for res in results]
        formatted_snippets = [
            f"{res.chunk.format_citation()} {res.chunk.text}" for res in results
        ]

        context_payload: dict[str, Any] = {
            "query": query,
            "top_chunks": chunk_dicts,
            "retrieved_context": formatted_snippets,
            "history": message.payload.get("history", []),
            "reply_to": message.payload.get("reply_to", message.sender),
        }

        forward_to = message.payload.get("forward_to")
        if forward_to:
            llm_reply = self.send(
                receiver=forward_to,
                msg_type=MCPMessageType.CONTEXT_RESPONSE,
                payload=context_payload,
                trace_id=message.trace_id,
            )
            if llm_reply is not None:
                return llm_reply

        return self.reply(message, MCPMessageType.CONTEXT_RESPONSE, context_payload)
