"""Tests for multi-format document parsing (PDF, PPTX, CSV, DOCX, TXT, Markdown)."""

from __future__ import annotations

import io

from docx import Document
from pptx import Presentation

from src.parsers import MultiFormatDocumentParser


def _make_pdf_bytes(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))

    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Q1 Sales Review"
    slide.placeholders[1].text = "Revenue grew 24% YoY to $4.2M."
    slide.notes_slide.notes_text_frame.text = "Highlight enterprise renewals."
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    doc = Document()
    doc.add_heading("Engineering KPIs", level=1)
    doc.add_paragraph("Deployment frequency reached 12 releases per week.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Q1 Value"
    table.cell(1, 0).text = "Uptime"
    table.cell(1, 1).text = "99.98%"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_all_supported_formats() -> None:
    parser = MultiFormatDocumentParser(chunk_size=400, chunk_overlap=50)

    pdf_chunks = parser.parse_and_chunk_bytes(
        _make_pdf_bytes("Q1 KPI summary: Net Retention is 118%."), "sales_review.pdf"
    )
    assert len(pdf_chunks) == 1
    assert pdf_chunks[0].file_type == "pdf"
    assert pdf_chunks[0].location == "Page 1"
    assert "Net Retention is 118%" in pdf_chunks[0].text

    pptx_chunks = parser.parse_and_chunk_bytes(_make_pptx_bytes(), "deck.pptx")
    assert len(pptx_chunks) == 1
    assert pptx_chunks[0].file_type == "pptx"
    assert pptx_chunks[0].location == "Slide 1"
    assert "Revenue grew 24%" in pptx_chunks[0].text
    assert "enterprise renewals" in pptx_chunks[0].text

    csv_data = b"quarter,kpi,value\nQ1,ARR,$12.5M\nQ1,Churn,1.8%\n"
    csv_chunks = parser.parse_and_chunk_bytes(csv_data, "metrics.csv")
    assert len(csv_chunks) == 1
    assert csv_chunks[0].file_type == "csv"
    assert "ARR" in csv_chunks[0].text
    assert "Churn" in csv_chunks[0].text

    docx_chunks = parser.parse_and_chunk_bytes(_make_docx_bytes(), "kpis.docx")
    assert len(docx_chunks) >= 2
    combined_docx = "\n".join(c.text for c in docx_chunks)
    assert "Deployment frequency" in combined_docx
    assert "99.98%" in combined_docx

    txt_chunks = parser.parse_and_chunk_bytes(
        b"Customer satisfaction score (CSAT) averaged 4.7/5 in Q1.", "notes.txt"
    )
    assert len(txt_chunks) == 1
    assert txt_chunks[0].file_type == "txt"

    md_chunks = parser.parse_and_chunk_bytes(
        b"# Overview\nCore platform launched.\n\n## Q1 Targets\nTarget latency < 120ms.",
        "roadmap.md",
    )
    assert len(md_chunks) == 2
    assert md_chunks[0].file_type == "markdown"
    assert md_chunks[1].location == "Q1 Targets"
