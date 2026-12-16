"""End-to-end tests for MCP protocol messages, agents, vector retrieval, and multi-turn QA."""

from __future__ import annotations

from typing import Any, Sequence

from src.agents import CoordinatorAgent
from src.llm import BaseLLMProvider
from src.mcp import MCPMessage, MCPMessageBus, MCPMessageType
from src.vectorstore import LocalTfidfEmbedder


class RecordingLLMProvider(BaseLLMProvider):
    """Test LLM provider capturing prompt inputs and conversation history."""

    provider_name = "mock-llm"
    model_name = "mock-rag-1"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        self.calls.append(
            {
                "query": query,
                "context_chunks": list(context_chunks),
                "history": list(history or []),
            }
        )
        top_text = context_chunks[0]["text"] if context_chunks else "none"
        top_src = (
            f"[{context_chunks[0]['source']} | {context_chunks[0]['location']}]"
            if context_chunks
            else "[none]"
        )
        return f"Answer for '{query}' from {top_src}: {top_text}"


def test_mcp_message_serialization_and_bus() -> None:
    bus = MCPMessageBus()
    observed: list[MCPMessage] = []
    bus.subscribe(None, observed.append)

    bus.register_agent(
        "LLMResponseAgent",
        lambda msg: MCPMessage(
            sender="LLMResponseAgent",
            receiver=msg.sender,
            type=MCPMessageType.LLM_RESPONSE,
            trace_id=msg.trace_id,
            payload={"ok": True},
        ),
    )

    msg = MCPMessage(
        sender="RetrievalAgent",
        receiver="LLMResponseAgent",
        type=MCPMessageType.CONTEXT_RESPONSE,
        trace_id="abc-123",
        payload={"top_chunks": ["chunk 1"], "query": "What are the KPIs?"},
    )
    protocol_dict = msg.to_protocol_dict()
    assert set(protocol_dict.keys()) == {
        "sender",
        "receiver",
        "type",
        "trace_id",
        "payload",
    }

    reply = bus.publish(msg)
    assert reply is not None
    assert reply.type == "LLM_RESPONSE"
    assert reply.trace_id == "abc-123"
    assert len(bus.get_trace("abc-123")) == 2
    assert len(observed) == 2


def test_end_to_end_agentic_rag_workflow_and_multiturn() -> None:
    mock_llm = RecordingLLMProvider()
    coordinator = CoordinatorAgent(
        embedder=LocalTfidfEmbedder(),
        llm_provider=mock_llm,
    )

    ingest_report = coordinator.ingest_files(
        files=[
            {
                "filename": "metrics.csv",
                "data": b"quarter,kpi,value\nQ1,Net Revenue Retention,118%\nQ1,Gross Margin,76%\n",
            },
            {
                "filename": "summary.md",
                "data": b"# Q1 Highlights\nEnterprise ARR grew by 31% in Q1 due to new healthcare accounts.",
            },
        ],
        trace_id="ingest-001",
    )

    assert ingest_report.added_chunks == 2
    assert ingest_report.total_indexed_chunks == 2
    assert [m["type"] for m in ingest_report.mcp_trace] == [
        "INGEST_REQUEST",
        "INDEX_REQUEST",
        "INDEX_RESULT",
    ]

    # Turn 1
    res1 = coordinator.ask(
        query="What KPIs were tracked in Q1?",
        top_k=2,
        trace_id="rag-457",
    )
    assert "Net Revenue Retention" in res1.answer or "Enterprise ARR" in res1.answer
    assert len(res1.sources) == 2
    assert res1.trace_id == "rag-457"
    assert [(m["sender"], m["receiver"], m["type"]) for m in res1.mcp_trace] == [
        ("CoordinatorAgent", "RetrievalAgent", "RETRIEVAL_REQUEST"),
        ("RetrievalAgent", "LLMResponseAgent", "CONTEXT_RESPONSE"),
        ("LLMResponseAgent", "CoordinatorAgent", "LLM_RESPONSE"),
    ]
    assert "top_chunks" in res1.mcp_trace[1]["payload"]
    assert "retrieved_context" in res1.mcp_trace[1]["payload"]

    # Turn 2 (multi-turn history forwarded through MCP to LLMResponseAgent)
    history = [
        {"role": "user", "content": res1.query},
        {"role": "assistant", "content": res1.answer},
    ]
    res2 = coordinator.ask(
        query="Which sector drove the ARR growth?",
        history=history,
        top_k=2,
        trace_id="rag-458",
    )
    assert "healthcare" in res2.answer.lower()
    assert len(mock_llm.calls) == 2
    assert len(mock_llm.calls[1]["history"]) == 2


def test_extractive_fallback_source_filter_and_removal() -> None:
    coordinator = CoordinatorAgent(embedder=LocalTfidfEmbedder())
    report = coordinator.ingest_files(
        files=[
            {
                "filename": "alpha.txt",
                "data": b"Alpha product latency is 42ms and uptime is 99.99%.",
            },
            {
                "filename": "beta.txt",
                "data": b"Beta product latency is 88ms and revenue reached $3M.",
            },
        ]
    )
    assert report.added_chunks == 2

    filtered = coordinator.ask(
        query="What is the latency?",
        source_filter=["beta.txt"],
        top_k=2,
    )
    assert len(filtered.sources) == 1
    assert filtered.sources[0]["source"] == "beta.txt"
    assert "88ms" in filtered.answer

    removed = coordinator.remove_document("beta.txt")
    assert removed == 1
    assert coordinator.vector_store.size == 1

