"""CoordinatorAgent: orchestrates document ingestion and multi-turn RAG QA over MCP."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.agents.base import BaseAgent
from src.agents.ingestion_agent import IngestionAgent
from src.agents.llm_response_agent import LLMResponseAgent
from src.agents.retrieval_agent import RetrievalAgent
from src.llm.provider import BaseLLMProvider
from src.mcp.bus import MCPMessageBus
from src.mcp.schema import MCPMessage, MCPMessageType
from src.vectorstore.embeddings import BaseEmbedder, create_embedder
from src.vectorstore.store import FAISSVectorStore


@dataclass
class QAResult:
    """Structured result returned to the UI/caller for a user question."""

    trace_id: str
    query: str
    answer: str
    sources: list[dict[str, Any]]
    provider: str
    model: str
    mcp_trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class IngestionReport:
    """Structured report returned to the UI/caller after document ingestion."""

    trace_id: str
    added_chunks: int
    total_indexed_chunks: int
    documents: list[dict[str, Any]]
    errors: list[dict[str, str]]
    sources: dict[str, int]
    mcp_trace: list[dict[str, Any]] = field(default_factory=list)


class CoordinatorAgent(BaseAgent):
    """Top-level orchestrator coordinating Ingestion, Retrieval, and LLMResponse agents via MCP."""

    def __init__(
        self,
        bus: MCPMessageBus | None = None,
        embedder: BaseEmbedder | None = None,
        llm_provider: BaseLLMProvider | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.bus = bus or MCPMessageBus()
        self.vector_store = FAISSVectorStore(
            embedder=embedder or create_embedder("auto")
        )
        self.ingestion_agent = IngestionAgent(
            bus=self.bus, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.retrieval_agent = RetrievalAgent(
            bus=self.bus, vector_store=self.vector_store
        )
        self.llm_agent = LLMResponseAgent(
            bus=self.bus, llm_provider=llm_provider
        )
        super().__init__(name="CoordinatorAgent", bus=self.bus)

    def handle_message(self, message: MCPMessage) -> MCPMessage | None:
        return message

    def ingest_files(
        self,
        files: Sequence[dict[str, Any]],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        trace_id: str | None = None,
    ) -> IngestionReport:
        """Orchestrate IngestionAgent -> RetrievalAgent indexing using MCP messages."""
        tid = trace_id or f"ingest-{uuid.uuid4().hex[:8]}"
        payload: dict[str, Any] = {
            "files": list(files),
            "forward_to": "RetrievalAgent",
        }
        if chunk_size is not None:
            payload["chunk_size"] = chunk_size
        if chunk_overlap is not None:
            payload["chunk_overlap"] = chunk_overlap

        reply = self.send(
            receiver="IngestionAgent",
            msg_type=MCPMessageType.INGEST_REQUEST,
            payload=payload,
            trace_id=tid,
        )

        trace_dicts = [m.to_protocol_dict() for m in self.bus.get_trace(tid)]
        res_payload = reply.payload if reply else {}

        return IngestionReport(
            trace_id=tid,
            added_chunks=int(res_payload.get("added_chunks", 0)),
            total_indexed_chunks=int(
                res_payload.get("total_indexed_chunks", self.vector_store.size)
            ),
            documents=res_payload.get("documents", []),
            errors=res_payload.get("errors", []),
            sources=res_payload.get("sources", self.vector_store.get_source_stats()),
            mcp_trace=trace_dicts,
        )

    def ask(
        self,
        query: str,
        history: Sequence[dict[str, str]] | None = None,
        top_k: int = 5,
        source_filter: Sequence[str] | None = None,
        trace_id: str | None = None,
    ) -> QAResult:
        """Orchestrate RetrievalAgent -> LLMResponseAgent QA workflow over MCP."""
        tid = trace_id or f"rag-{uuid.uuid4().hex[:8]}"
        reply = self.send(
            receiver="RetrievalAgent",
            msg_type=MCPMessageType.RETRIEVAL_REQUEST,
            payload={
                "query": query,
                "top_k": top_k,
                "source_filter": list(source_filter) if source_filter else None,
                "history": list(history) if history else [],
                "forward_to": "LLMResponseAgent",
                "reply_to": self.name,
            },
            trace_id=tid,
        )

        trace_dicts = [m.to_protocol_dict() for m in self.bus.get_trace(tid)]
        res_payload = reply.payload if reply else {}

        return QAResult(
            trace_id=tid,
            query=query,
            answer=res_payload.get("answer", ""),
            sources=res_payload.get("sources", []),
            provider=res_payload.get("provider", self.llm_agent.llm_provider.provider_name),
            model=res_payload.get("model", ""),
            mcp_trace=trace_dicts,
        )

    def update_llm_provider(self, llm_provider: BaseLLMProvider) -> None:
        self.llm_agent.set_provider(llm_provider)

    def update_embedder(self, embedder: BaseEmbedder) -> None:
        self.vector_store.set_embedder(embedder)

    def remove_document(self, filename: str) -> int:
        return self.vector_store.remove_source(filename)

    def clear_knowledge_base(self) -> None:
        self.vector_store.clear()
