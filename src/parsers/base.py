"""Shared data models and text chunking utilities for document ingestion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedSection:
    """Represents a logical section extracted from a document (e.g., page, slide, sheet)."""

    text: str
    source: str
    file_type: str
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """Represents an indexed text chunk with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    file_type: str
    location: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_citation(self) -> str:
        """Return a concise citation header for prompts and UI cards."""
        return f"[{self.source} | {self.location}]"


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks along natural boundaries where possible."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, newline, sentence, or space
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                candidate = cleaned.rfind(sep, start + chunk_size // 2, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def make_chunk_id(source: str, location: str, chunk_index: int, text: str) -> str:
    """Create a deterministic chunk identifier."""
    digest = hashlib.sha1(
        f"{source}|{location}|{chunk_index}|{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{source}#{chunk_index}-{digest}"
