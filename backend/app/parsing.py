"""Document parsing adapter: Docling for PDF/DOCX (tables whole, section path, page, Gemini captions) with legacy fallback."""
from __future__ import annotations

from io import BytesIO
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from fastapi import HTTPException
from .config import ENABLE_DOCLING, GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf", ".docx", ".xlsx"}


def caption_figure_with_gemini(image_bytes: bytes, mime_type: str = "image/png") -> str | None:
    """Generate a concise caption for an extracted figure when GEMINI_API_KEY is set."""
    if not GEMINI_API_KEY or not image_bytes:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        res = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                "Provide a concise 1-sentence caption describing the chart, diagram, or table in this figure.",
            ],
        )
        return res.text.strip() if getattr(res, "text", None) else None
    except Exception as exc:
        logger.warning("Gemini figure captioning failed: %s", exc)
        return None


def _parse_with_docling(filename: str, raw: bytes) -> list[dict] | None:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        return None
    try:
        from docling.document_converter import DocumentConverter
    except Exception:
        return None

    tmp_path: str | None = None
    try:
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        converter = DocumentConverter()
        result = converter.convert(tmp_path)
        doc = result.document
        blocks: list[dict] = []
        section_stack: list[str] = []

        # Iterate Docling document items preserving tables whole, headings, and page metadata
        for item, _level in getattr(doc, "iterate_items", lambda: [])():
            label = str(getattr(item, "label", "")).lower()
            prov = getattr(item, "prov", None) or []
            page = getattr(prov[0], "page_no", None) if prov else None

            if "heading" in label or "title" in label:
                heading_txt = getattr(item, "text", "") or ""
                if heading_txt.strip():
                    section_stack = [heading_txt.strip()]
                    blocks.append(
                        {"text": heading_txt.strip(), "kind": "heading", "section_path": " > ".join(section_stack), "page": page}
                    )
            elif "table" in label:
                md_table = item.export_to_markdown() if hasattr(item, "export_to_markdown") else str(item)
                if md_table.strip():
                    blocks.append(
                        {"text": md_table.strip(), "kind": "table", "section_path": " > ".join(section_stack), "page": page}
                    )
            elif "picture" in label or "figure" in label:
                caption = getattr(item, "caption_text", lambda: "")() if callable(getattr(item, "caption_text", None)) else ""
                if not caption and hasattr(item, "get_image"):
                    try:
                        img = item.get_image(doc)
                        if img is not None:
                            buf = BytesIO()
                            img.save(buf, format="PNG")
                            caption = caption_figure_with_gemini(buf.getvalue()) or ""
                    except Exception:
                        pass
                if caption:
                    blocks.append(
                        {"text": f"[Figure] {caption}", "kind": "figure", "section_path": " > ".join(section_stack), "page": page}
                    )
            else:
                txt = getattr(item, "text", "") or ""
                if txt.strip():
                    blocks.append(
                        {"text": txt.strip(), "kind": "paragraph", "section_path": " > ".join(section_stack), "page": page}
                    )

        if not blocks and hasattr(doc, "export_to_markdown"):
            md = doc.export_to_markdown()
            if md.strip():
                blocks.append({"text": md.strip(), "kind": "paragraph", "section_path": "", "page": None})
        return blocks or None
    except Exception as exc:
        logger.warning("Docling conversion failed (%s) — falling back to legacy parser.", exc)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def _parse_legacy(filename: str, raw: bytes) -> list[dict]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "Supported formats: PDF, DOCX, TXT, CSV, XLSX, Markdown")
    try:
        if suffix == ".docx":
            from docx import Document

            document = Document(BytesIO(raw))
            blocks: list[dict] = []
            section = ""
            for p in document.paragraphs:
                txt = p.text.strip()
                if not txt:
                    continue
                style_name = getattr(getattr(p, "style", None), "name", "") or ""
                if "Heading" in style_name:
                    section = txt
                blocks.append({"text": txt, "kind": "paragraph", "section_path": section, "page": None})
            for table in document.tables:
                rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
                if rows:
                    blocks.append({"text": "\n".join(rows), "kind": "table", "section_path": section, "page": None})
            return blocks

        if suffix == ".pdf":
            from pypdf import PdfReader

            blocks = []
            for idx, page in enumerate(PdfReader(BytesIO(raw)).pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    blocks.append({"text": txt, "kind": "paragraph", "section_path": "", "page": idx})
            return blocks

        if suffix == ".xlsx":
            from openpyxl import load_workbook

            workbook = load_workbook(BytesIO(raw), read_only=True, data_only=True)
            blocks = []
            for sheet in workbook.worksheets:
                rows = [
                    " | ".join("" if value is None else str(value) for value in row)
                    for row in sheet.iter_rows(values_only=True)
                ]
                if rows:
                    blocks.append(
                        {"text": f"Sheet: {sheet.title}\n" + "\n".join(rows), "kind": "table", "section_path": sheet.title, "page": None}
                    )
            return blocks

        text = raw.decode("utf-8-sig", errors="replace")
        return [{"text": text, "kind": "paragraph", "section_path": "", "page": None}]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Unable to extract text from {suffix[1:].upper()} file: {exc}")


def parse_document(filename: str, raw: bytes, enable_docling: bool | None = None) -> list[dict]:
    """Parse uploaded document into structured blocks with section_path and page metadata."""
    use_docling = ENABLE_DOCLING if enable_docling is None else enable_docling
    if os.getenv("ENABLE_DOCLING", "").lower() == "true" and enable_docling is None:
        use_docling = True

    if use_docling:
        docling_blocks = _parse_with_docling(filename, raw)
        if docling_blocks:
            return docling_blocks
    return _parse_legacy(filename, raw)
