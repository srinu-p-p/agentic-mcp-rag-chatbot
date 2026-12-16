"""IngestionAgent: parses and chunks multi-format documents upon MCP INGEST_REQUEST."""

from __future__ import annotations

from typing import Any

from src.agents.base import BaseAgent
from src.mcp.bus import MCPMessageBus
from src.mcp.schema import MCPMessage, MCPMessageType
from src.parsers.base import DocumentChunk
from src.parsers.document_parser import MultiFormatDocumentParser


class IngestionAgent(BaseAgent):
    """Agent responsible for parsing and chunking uploaded documents."""

    def __init__(
        self,
        bus: MCPMessageBus,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.parser = MultiFormatDocumentParser(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        super().__init__(name="IngestionAgent", bus=bus)

    def handle_message(self, message: MCPMessage) -> MCPMessage | None:
        if message.type != MCPMessageType.INGEST_REQUEST.value:
            return self.reply(
                message,
                MCPMessageType.ERROR,
                {"error": f"IngestionAgent cannot handle '{message.type}'"},
            )

        files = message.payload.get("files", [])
        chunk_size = message.payload.get("chunk_size")
        chunk_overlap = message.payload.get("chunk_overlap")
        if chunk_size or chunk_overlap:
            parser = MultiFormatDocumentParser(
                chunk_size=chunk_size or self.parser.chunk_size,
                chunk_overlap=chunk_overlap if chunk_overlap is not None else self.parser.chunk_overlap,
            )
        else:
            parser = self.parser

        all_chunks: list[DocumentChunk] = []
        document_summaries: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for item in files:
            filename = item.get("filename", "unknown")
            try:
                if "data" in item and item["data"] is not None:
                    raw_bytes = item["data"]
                    if isinstance(raw_bytes, str):
                        raw_bytes = raw_bytes.encode("utf-8")
                    chunks = parser.parse_and_chunk_bytes(raw_bytes, filename)
                elif "path" in item and item["path"]:
                    chunks = parser.parse_and_chunk_file(item["path"])
                    filename = item.get("filename") or str(item["path"])
                else:
                    raise ValueError("File entry must include 'data' or 'path'.")

                all_chunks.extend(chunks)
                document_summaries.append(
                    {
                        "filename": filename,
                        "file_type": chunks[0].file_type if chunks else "empty",
                        "chunk_count": len(chunks),
                    }
                )
            except Exception as exc:
                errors.append({"filename": filename, "error": str(exc)})

        result_payload = {
            "chunks": all_chunks,
            "documents": document_summaries,
            "total_chunks": len(all_chunks),
            "errors": errors,
        }

        forward_to = message.payload.get("forward_to")
        if forward_to and all_chunks:
            index_reply = self.send(
                receiver=forward_to,
                msg_type=MCPMessageType.INDEX_REQUEST,
                payload={
                    "chunks": all_chunks,
                    "documents": document_summaries,
                    "errors": errors,
                },
                trace_id=message.trace_id,
            )
            if index_reply is not None:
                return index_reply

        return self.reply(message, MCPMessageType.INGEST_RESULT, result_payload)
