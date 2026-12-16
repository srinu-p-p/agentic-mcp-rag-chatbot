# Agentic Multi-Format RAG Chatbot (MCP)

An agent-based Retrieval-Augmented Generation (RAG) chatbot for multi-format document QA that uses structured **Model Context Protocol (MCP)** messages for inter-agent communication.

## Architecture

```
UI (Streamlit)
   │
   ▼
CoordinatorAgent ──(INGEST_REQUEST)──▶ IngestionAgent ──(INDEX_REQUEST)──▶ RetrievalAgent
   │                                                                              │
   ├──(RETRIEVAL_REQUEST)─────────────────────────────────────────────────────────┤
   │                                                                              ▼ (CONTEXT_RESPONSE)
   ◀──────────────────────────────(LLM_RESPONSE)────────────────────────── LLMResponseAgent
```

### Core Components

- **MCP Layer (`src/mcp/`)**
  - `MCPMessage`: Structured envelope with `sender`, `receiver`, `type`, `trace_id`, and `payload`.
  - `MCPMessageBus`: In-memory point-to-point router + pub/sub bus with per-`trace_id` audit history.
- **Multi-Format Document Parsers (`src/parsers/`)**
  - `.pdf` (`pypdf`, page-level metadata)
  - `.pptx` (`python-pptx`, slide text, tables, speaker notes)
  - `.csv` (header-preserving row batches)
  - `.docx` (`python-docx`, headings, paragraphs, tables)
  - `.txt` / `.md` (section/heading-aware text extraction)
- **Vector Store & Embeddings (`src/vectorstore/`)**
  - `FAISSVectorStore`: Cosine similarity via `faiss.IndexFlatIP` on L2-normalized vectors.
  - Pluggable embedders: `LocalTfidfEmbedder` (instant offline), `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`), `GeminiEmbedder`, `OpenAIEmbedder`.
- **Agents (`src/agents/`)**
  - `IngestionAgent`: Parses and chunks uploaded documents.
  - `RetrievalAgent`: Embeds chunks, updates FAISS index, and retrieves top-k context chunks.
  - `LLMResponseAgent`: Formats RAG prompt with conversation history & retrieved context and calls the configured LLM (`Gemini`, `OpenAI`-compatible, `Ollama`, or offline `ExtractiveFallbackProvider`).
  - `CoordinatorAgent`: Orchestrates ingestion and multi-turn QA across agents over MCP.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```bash
pytest -v
```
