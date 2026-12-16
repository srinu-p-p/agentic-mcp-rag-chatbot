"""Unified LLM provider interface supporting Gemini, OpenAI-compatible APIs, Ollama, and offline fallback."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Any, Sequence


SYSTEM_PROMPT = (
    "You are an accurate, helpful RAG assistant. Answer the user's question "
    "strictly based on the provided document context and conversation history. "
    "Cite sources inline using [filename | location] notation when referencing facts. "
    "If the context does not contain enough information to answer, clearly state what is missing."
)


def build_rag_messages(
    query: str,
    context_chunks: Sequence[dict[str, Any]],
    history: Sequence[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages combining system prompt, conversation history, context, and query."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for turn in history[-8:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    if context_chunks:
        context_blocks = []
        for idx, item in enumerate(context_chunks, start=1):
            source = item.get("source", "unknown")
            location = item.get("location", "")
            score = item.get("score")
            score_str = f" (score: {score:.3f})" if isinstance(score, (int, float)) else ""
            header = f"[{idx}] [{source} | {location}]{score_str}"
            context_blocks.append(f"{header}\n{item.get('text', '')}")
        formatted_context = "\n\n---\n\n".join(context_blocks)
    else:
        formatted_context = "(No matching document context retrieved.)"

    user_prompt = (
        f"Retrieved Document Context:\n{formatted_context}\n\n"
        f"User Question: {query}\n\n"
        "Provide a clear, concise answer grounded in the context above and cite sources."
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


class BaseLLMProvider(ABC):
    """Abstract interface for LLM response generation."""

    provider_name: str = "base"

    @abstractmethod
    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        """Generate an answer grounded in retrieved context chunks."""


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini LLM provider via google-generativeai."""

    provider_name = "gemini"

    def __init__(
        self, api_key: str | None = None, model_name: str = "gemini-2.0-flash"
    ) -> None:
        import google.generativeai as genai

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("Gemini API key is required.")
        genai.configure(api_key=resolved_key)
        self.model_name = model_name
        self._model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_PROMPT,
        )

    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        messages = build_rag_messages(query, context_chunks, history)
        prompt_parts = []
        for msg in messages[1:]:
            prefix = "User" if msg["role"] == "user" else "Assistant"
            prompt_parts.append(f"{prefix}: {msg['content']}")
        response = self._model.generate_content("\n\n".join(prompt_parts))
        return (getattr(response, "text", "") or "").strip()


class OpenAILLMProvider(BaseLLMProvider):
    """OpenAI-compatible Chat Completions provider (OpenAI, Groq, OpenRouter, etc.)."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OpenAI-compatible API key is required.")
        self.api_key = resolved_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        import httpx

        messages = build_rag_messages(query, context_chunks, history)
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": messages,
                "temperature": 0.2,
            },
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()


class OllamaLLMProvider(BaseLLMProvider):
    """Local Ollama provider via `/api/chat`."""

    provider_name = "ollama"

    def __init__(
        self,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        import httpx

        messages = build_rag_messages(query, context_chunks, history)
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model_name,
                "messages": messages,
                "stream": False,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()


class ExtractiveFallbackProvider(BaseLLMProvider):
    """Offline extractive RAG responder used when no external LLM API or Ollama server is configured."""

    provider_name = "extractive-local"
    model_name = "extractive-synthesizer"

    def generate(
        self,
        query: str,
        context_chunks: Sequence[dict[str, Any]],
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        if not context_chunks:
            return (
                "No relevant document passages were found for your question. "
                "Please upload documents or rephrase your query."
            )

        query_terms = {
            tok
            for tok in re.findall(r"[a-zA-Z0-9]+", query.lower())
            if len(tok) > 2
        }

        scored_sentences: list[tuple[float, str, str]] = []
        for item in context_chunks[:5]:
            source = item.get("source", "unknown")
            location = item.get("location", "")
            citation = f"[{source} | {location}]"
            chunk_score = float(item.get("score", 0.0))
            text = item.get("text", "")
            sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
            for sent in sentences:
                sent_clean = sent.strip()
                if len(sent_clean) < 8:
                    continue
                sent_terms = set(re.findall(r"[a-zA-Z0-9]+", sent_clean.lower()))
                overlap = len(query_terms & sent_terms)
                combined_score = overlap * 2.0 + chunk_score
                scored_sentences.append((combined_score, sent_clean, citation))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        seen_text: set[str] = set()
        selected: list[str] = []
        for _, sent, citation in scored_sentences:
            if sent in seen_text:
                continue
            seen_text.add(sent)
            selected.append(f"- {sent} {citation}")
            if len(selected) >= 5:
                break

        if not selected:
            top = context_chunks[0]
            return (
                f"Based on [{top.get('source')} | {top.get('location')}]:\n\n"
                f"{top.get('text', '')[:500]}"
            )

        return (
            "Here are the most relevant findings from your uploaded documents "
            "(generated in offline extractive mode; configure Gemini, OpenAI, or Ollama for full generative synthesis):\n\n"
            + "\n".join(selected)
        )


def create_llm_provider(
    provider: str = "extractive",
    api_key: str | None = None,
    model_name: str | None = None,
    base_url: str | None = None,
) -> BaseLLMProvider:
    """Factory for creating an LLM provider."""
    choice = provider.lower().strip()
    if choice == "gemini":
        return GeminiLLMProvider(
            api_key=api_key,
            model_name=model_name or "gemini-2.0-flash",
        )
    if choice == "openai":
        return OpenAILLMProvider(
            api_key=api_key,
            model_name=model_name or "gpt-4o-mini",
            base_url=base_url or "https://api.openai.com/v1",
        )
    if choice == "ollama":
        return OllamaLLMProvider(
            model_name=model_name or "llama3.2",
            base_url=base_url or "http://localhost:11434",
        )
    if choice in {"extractive", "local", "fallback"}:
        return ExtractiveFallbackProvider()
    raise ValueError(f"Unknown LLM provider: {provider}")
