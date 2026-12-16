"""Multi-format document parser supporting PDF, PPTX, CSV, DOCX, TXT, and Markdown."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import BinaryIO

from src.parsers.base import DocumentChunk, ParsedSection, chunk_text, make_chunk_id

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".csv", ".docx", ".txt", ".md", ".markdown"}


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_pdf(data: bytes, filename: str) -> list[ParsedSection]:
    """Extract text per page from a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sections: list[ParsedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(
                ParsedSection(
                    text=text,
                    source=filename,
                    file_type="pdf",
                    location=f"Page {idx}",
                    metadata={"page": idx, "total_pages": len(reader.pages)},
                )
            )
    return sections


def parse_pptx(data: bytes, filename: str) -> list[ParsedSection]:
    """Extract slide titles, body text, tables, and speaker notes from a PPTX file."""
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    sections: list[ParsedSection] = []
    total_slides = len(prs.slides)

    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                shape_text = "\n".join(
                    p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()
                )
                if shape_text:
                    parts.append(shape_text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        combined = "\n".join(parts).strip()
        if combined:
            sections.append(
                ParsedSection(
                    text=f"Slide {idx}:\n{combined}",
                    source=filename,
                    file_type="pptx",
                    location=f"Slide {idx}",
                    metadata={"slide": idx, "total_slides": total_slides},
                )
            )
    return sections


def parse_csv(data: bytes, filename: str, rows_per_section: int = 20) -> list[ParsedSection]:
    """Extract CSV rows grouped into readable sections that preserve column headers."""
    text = _decode_bytes(data)
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []

    headers = [h.strip() for h in rows[0]]
    data_rows = rows[1:]
    if not data_rows:
        return [
            ParsedSection(
                text="Columns: " + ", ".join(headers),
                source=filename,
                file_type="csv",
                location="Header",
                metadata={"columns": headers, "row_count": 0},
            )
        ]

    sections: list[ParsedSection] = []
    for start in range(0, len(data_rows), rows_per_section):
        batch = data_rows[start : start + rows_per_section]
        formatted_lines = [f"Columns: {' | '.join(headers)}"]
        for offset, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i}'}: {val.strip()}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                formatted_lines.append(f"Row {offset}: " + "; ".join(pairs))

        end_row = start + len(batch)
        sections.append(
            ParsedSection(
                text="\n".join(formatted_lines),
                source=filename,
                file_type="csv",
                location=f"Rows {start + 1}-{end_row}",
                metadata={
                    "columns": headers,
                    "row_start": start + 1,
                    "row_end": end_row,
                },
            )
        )
    return sections


def parse_docx(data: bytes, filename: str) -> list[ParsedSection]:
    """Extract paragraphs and tables from a DOCX file."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    sections: list[ParsedSection] = []

    current_heading = "Document Body"
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            sections.append(
                ParsedSection(
                    text="\n".join(buffer),
                    source=filename,
                    file_type="docx",
                    location=current_heading,
                    metadata={"heading": current_heading},
                )
            )
            buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            flush_buffer()
            current_heading = text
            buffer.append(text)
        else:
            buffer.append(text)
    flush_buffer()

    for idx, table in enumerate(doc.tables, start=1):
        table_lines: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                table_lines.append(" | ".join(cells))
        if table_lines:
            sections.append(
                ParsedSection(
                    text="\n".join(table_lines),
                    source=filename,
                    file_type="docx",
                    location=f"Table {idx}",
                    metadata={"table_index": idx},
                )
            )

    return sections


def parse_text_or_markdown(data: bytes, filename: str, ext: str) -> list[ParsedSection]:
    """Extract sections from TXT or Markdown files, splitting Markdown on headings."""
    text = _decode_bytes(data).strip()
    if not text:
        return []

    file_type = "markdown" if ext in {".md", ".markdown"} else "txt"
    if file_type == "txt":
        return [
            ParsedSection(
                text=text,
                source=filename,
                file_type="txt",
                location="Full Text",
                metadata={},
            )
        ]

    # Split Markdown by ATX headings while keeping headings attached to their section
    heading_pattern = re.compile(r"^(#{1,6}\s+.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(text))
    if not matches:
        return [
            ParsedSection(
                text=text,
                source=filename,
                file_type="markdown",
                location="Document",
                metadata={},
            )
        ]

    sections: list[ParsedSection] = []
    if matches[0].start() > 0:
        intro = text[: matches[0].start()].strip()
        if intro:
            sections.append(
                ParsedSection(
                    text=intro,
                    source=filename,
                    file_type="markdown",
                    location="Introduction",
                    metadata={},
                )
            )

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        heading_title = match.group(1).lstrip("#").strip()
        if section_text:
            sections.append(
                ParsedSection(
                    text=section_text,
                    source=filename,
                    file_type="markdown",
                    location=heading_title or f"Section {i + 1}",
                    metadata={"heading": heading_title},
                )
            )
    return sections


class MultiFormatDocumentParser:
    """Dispatches parsing across PDF, PPTX, CSV, DOCX, TXT, and Markdown documents."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_bytes(self, data: bytes, filename: str) -> list[ParsedSection]:
        """Parse raw file bytes into logical sections based on file extension."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext}' for '{filename}'. "
                f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        if ext == ".pdf":
            return parse_pdf(data, filename)
        if ext == ".pptx":
            return parse_pptx(data, filename)
        if ext == ".csv":
            return parse_csv(data, filename)
        if ext == ".docx":
            return parse_docx(data, filename)
        return parse_text_or_markdown(data, filename, ext)

    def parse_file(self, file_path: str | Path) -> list[ParsedSection]:
        """Parse a file from disk."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")
        return self.parse_bytes(path.read_bytes(), path.name)

    def parse_stream(self, stream: BinaryIO, filename: str) -> list[ParsedSection]:
        """Parse a binary file-like object."""
        return self.parse_bytes(stream.read(), filename)

    def sections_to_chunks(self, sections: list[ParsedSection]) -> list[DocumentChunk]:
        """Convert parsed sections into overlapping DocumentChunks."""
        chunks: list[DocumentChunk] = []
        running_index = 0

        for section in sections:
            for piece in chunk_text(
                section.text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            ):
                chunk_id = make_chunk_id(
                    section.source, section.location, running_index, piece
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        source=section.source,
                        file_type=section.file_type,
                        location=section.location,
                        chunk_index=running_index,
                        metadata=dict(section.metadata),
                    )
                )
                running_index += 1
        return chunks

    def parse_and_chunk_bytes(self, data: bytes, filename: str) -> list[DocumentChunk]:
        """Parse raw bytes and return ready-to-index DocumentChunks."""
        sections = self.parse_bytes(data, filename)
        return self.sections_to_chunks(sections)

    def parse_and_chunk_file(self, file_path: str | Path) -> list[DocumentChunk]:
        """Parse a file on disk and return ready-to-index DocumentChunks."""
        sections = self.parse_file(file_path)
        return self.sections_to_chunks(sections)
