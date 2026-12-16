"""Streamlit UI for the Agentic RAG Chatbot using Model Context Protocol (MCP)."""

from __future__ import annotations

import os

import streamlit as st

from src.agents import CoordinatorAgent
from src.llm import create_llm_provider
from src.vectorstore import create_embedder

st.set_page_config(
    page_title="Agentic MCP RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)


def init_state() -> None:
    if "coordinator" not in st.session_state:
        st.session_state.coordinator = CoordinatorAgent(
            embedder=create_embedder("local-tfidf"),
            llm_provider=create_llm_provider("extractive"),
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_ingest_trace" not in st.session_state:
        st.session_state.last_ingest_trace = []
    if "active_embedder_key" not in st.session_state:
        st.session_state.active_embedder_key = ("local-tfidf", "", "")
    if "active_llm_key" not in st.session_state:
        st.session_state.active_llm_key = ("extractive", "", "", "")


init_state()
coordinator: CoordinatorAgent = st.session_state.coordinator

st.title("Agentic Multi-Format RAG Chatbot (MCP)")
st.caption(
    "Upload PDF, PPTX, CSV, DOCX, TXT, or Markdown files and ask multi-turn questions. "
    "CoordinatorAgent, IngestionAgent, RetrievalAgent, and LLMResponseAgent communicate via structured MCP messages."
)

# ---------------------------------------------------------------------------
# Sidebar: Configuration & Document Upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Supported: PDF, PPTX, CSV, DOCX, TXT, MD",
        type=["pdf", "pptx", "csv", "docx", "txt", "md", "markdown"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk Size (chars)", 300, 1500, 800, step=100)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 300, 120, step=20)

    if st.button("Ingest & Index Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one document first.")
        else:
            file_payloads = [
                {"filename": f.name, "data": f.getvalue()} for f in uploaded_files
            ]
            with st.spinner("Running IngestionAgent -> RetrievalAgent via MCP..."):
                report = coordinator.ingest_files(
                    files=file_payloads,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            st.session_state.last_ingest_trace = report.mcp_trace
            if report.added_chunks > 0:
                st.success(
                    f"Indexed {report.added_chunks} new chunks "
                    f"(Total: {report.total_indexed_chunks} chunks)."
                )
            else:
                st.info("No new chunks added (documents may already be indexed or empty).")
            for err in report.errors:
                st.error(f"{err['filename']}: {err['error']}")

    st.divider()
    st.header("2. Knowledge Base")
    source_stats = coordinator.vector_store.get_source_stats()
    if source_stats:
        for fname, count in source_stats.items():
            col_name, col_del = st.columns([4, 1])
            col_name.markdown(f"**{fname}** ({count} chunks)")
            if col_del.button("✕", key=f"del_{fname}", help=f"Remove {fname}"):
                coordinator.remove_document(fname)
                st.rerun()

        selected_sources = st.multiselect(
            "Filter search to documents (optional)",
            options=list(source_stats.keys()),
            default=[],
        )
        if st.button("Clear Knowledge Base", use_container_width=True):
            coordinator.clear_knowledge_base()
            st.session_state.last_ingest_trace = []
            st.rerun()
    else:
        selected_sources = []
        st.info("No documents indexed yet.")

    st.divider()
    st.header("3. Models & Retrieval")
    llm_choice = st.selectbox(
        "LLM Provider",
        options=["extractive", "gemini", "openai", "ollama"],
        format_func=lambda x: {
            "extractive": "Extractive Local (No API Key)",
            "gemini": "Google Gemini",
            "openai": "OpenAI / Compatible",
            "ollama": "Ollama (Local)",
        }[x],
    )

    
    llm_api_key = ""
    llm_base_url = ""
    llm_model = ""

    if llm_choice == "gemini":
        try:
            gemini_secret = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            gemini_secret = os.environ.get("GEMINI_API_KEY", "")
        llm_api_key = gemini_secret or os.environ.get("GEMINI_API_KEY", "")
        llm_model = st.text_input("Gemini Model", value="gemini-2.0-flash")

    elif llm_choice == "openai":
        llm_api_key = st.text_input(
            "OpenAI-compatible API Key",
            value=os.environ.get("OPENAI_API_KEY", ""),
            type="password",
        )
        llm_base_url = st.text_input(
            "API Base URL", value="https://api.openai.com/v1"
        )
        llm_model = st.text_input("Model", value="gpt-4o-mini")

    elif llm_choice == "ollama":
        llm_base_url = st.text_input(
            "Ollama URL", value="http://localhost:11434"
        )
        llm_model = st.text_input("Ollama Model", value="llama3.2")

    embed_choice = st.selectbox(
        "Embedding Provider",
        options=["local-tfidf", "huggingface", "gemini", "openai"],
        format_func=lambda x: {
            "local-tfidf": "Local TF-IDF (Instant Offline)",
            "huggingface": "HuggingFace (all-MiniLM-L6-v2)",
            "gemini": "Google Gemini Embeddings",
            "openai": "OpenAI Embeddings",
        }[x],
    )

    embed_api_key = ""
    if embed_choice in {"gemini", "openai"}:
        embed_api_key = llm_api_key or st.text_input(
            f"{embed_choice.title()} Embedding API Key",
            type="password",
        )

    top_k = st.slider("Top-K Retrieved Chunks", 1, 10, 5)

    if st.button("Apply Model Settings", use_container_width=True):
        try:
            new_llm_key = (llm_choice, llm_api_key, llm_model, llm_base_url)
            if new_llm_key != st.session_state.active_llm_key:
                provider = create_llm_provider(
                    provider=llm_choice,
                    api_key=llm_api_key or None,
                    model_name=llm_model or None,
                    base_url=llm_base_url or None,
                )
                coordinator.update_llm_provider(provider)
                st.session_state.active_llm_key = new_llm_key

            new_emb_key = (embed_choice, embed_api_key, "")
            if new_emb_key != st.session_state.active_embedder_key:
                embedder = create_embedder(
                    provider=embed_choice,
                    api_key=embed_api_key or None,
                )
                coordinator.update_embedder(embedder)
                st.session_state.active_embedder_key = new_emb_key

            st.success("Model settings applied.")
        except Exception as exc:
            st.error(f"Failed to apply settings: {exc}")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main Area: Chat History, Sources & MCP Trace
# ---------------------------------------------------------------------------
if st.session_state.last_ingest_trace:
    with st.expander("Last Document Ingestion MCP Trace", expanded=False):
        st.json(st.session_state.last_ingest_trace)

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"Source Context ({len(sources)} retrieved chunks)"):
                    for src in sources:
                        st.markdown(
                            f"**[{src.get('rank', '?')}] {src.get('source')} — "
                            f"{src.get('location')}** "
                            f"(score: `{src.get('score', 0):.3f}`)"
                        )
                        st.text(src.get("text", ""))
                        st.divider()
            mcp_trace = msg.get("mcp_trace") or []
            if mcp_trace:
                with st.expander(f"MCP Message Trace (`{msg.get('trace_id', '')}`)"):
                    st.json(mcp_trace)

user_query = st.chat_input("Ask a question about your uploaded documents...")

if user_query:
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    prior_turns = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.chat_history[:-1]
    ]

    with st.chat_message("assistant"):
        if coordinator.vector_store.size == 0:
            answer_text = (
                "No documents are currently indexed. Please upload and ingest "
                "one or more PDF, PPTX, CSV, DOCX, TXT, or Markdown files in the sidebar."
            )
            st.markdown(answer_text)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": [],
                    "mcp_trace": [],
                    "trace_id": "",
                }
            )
        else:
            with st.spinner("CoordinatorAgent orchestrating RetrievalAgent -> LLMResponseAgent via MCP..."):
                try:
                    result = coordinator.ask(
                        query=user_query,
                        history=prior_turns,
                        top_k=top_k,
                        source_filter=selected_sources or None,
                    )
                    answer_text = result.answer
                    sources = result.sources
                    mcp_trace = result.mcp_trace
                    trace_id = result.trace_id
                except Exception as exc:
                    answer_text = f"Error generating answer: {exc}"
                    sources = []
                    mcp_trace = []
                    trace_id = ""

            st.markdown(answer_text)
            if sources:
                with st.expander(f"Source Context ({len(sources)} retrieved chunks)"):
                    for src in sources:
                        st.markdown(
                            f"**[{src.get('rank', '?')}] {src.get('source')} — "
                            f"{src.get('location')}** "
                            f"(score: `{src.get('score', 0):.3f}`)"
                        )
                        st.text(src.get("text", ""))
                        st.divider()
            if mcp_trace:
                with st.expander(f"MCP Message Trace (`{trace_id}`)"):
                    st.json(mcp_trace)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                    "mcp_trace": mcp_trace,
                    "trace_id": trace_id,
                }
            )
