"""Lightweight attachment ingestion (.pptx, .pdf, images, text) with zero LibreOffice/OCR deps."""
from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PPTX_IMAGES = 12
MAX_PPTX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TEXT_CHARS = 60_000

_IMAGE_EXT_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_TEXT_EXTS = {".txt", ".md", ".csv", ".json"}
_ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
SUPPORTED_DESC = ".pptx, .pdf, .png, .jpg, .webp, .txt, .md"


@dataclass
class IngestResult:
    text_context: str = ""
    attachments: list[tuple[str, bytes]] = field(default_factory=list)
    summary: str = ""


def _extract_pptx(data: bytes) -> IngestResult:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    slide_chunks: list[str] = []
    images: list[tuple[str, bytes]] = []
    skipped_images = 0

    for s_idx, slide in enumerate(prs.slides, start=1):
        lines: list[str] = [f"=== Slide {s_idx} ==="]
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    txt = (para.text or "").strip()
                    if txt:
                        lines.append(txt)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
            # Embedded pictures (skip duplicates/oversized assets).
            if getattr(shape, "shape_type", None) == 13 and hasattr(shape, "image"):
                try:
                    img = shape.image
                    ctype = (img.content_type or "").lower().split(";")[0].strip()
                    blob = img.blob
                except Exception:
                    continue
                if ctype not in _ALLOWED_IMAGE_MIMES or len(blob) > MAX_PPTX_IMAGE_BYTES:
                    skipped_images += 1
                    continue
                if len(images) < MAX_PPTX_IMAGES:
                    images.append((ctype, blob))
                else:
                    skipped_images += 1
        try:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            notes = ""
        if notes:
            lines.append(f"[Notes] {notes}")
        if len(lines) > 1:
            slide_chunks.append("\n".join(lines))

    text_ctx = "\n\n".join(slide_chunks)[:MAX_TEXT_CHARS]
    note_parts = [f"{len(prs.slides)} slide(s)"]
    if images:
        note_parts.append(f"{len(images)} image(s)")
    if skipped_images:
        note_parts.append(f"{skipped_images} skipped image(s)")
    return IngestResult(text_context=text_ctx, attachments=images, summary=", ".join(note_parts))


def ingest_bytes(filename: str, data: bytes, mime_type: str = "") -> IngestResult:
    """Parse an uploaded file into prompt text and multimodal (mime, bytes) attachments."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File too large ({len(data) // (1024 * 1024)} MB). Max is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename or "").suffix.lower()
    mime = (mime_type or "").lower().split(";")[0].strip()

    if ext == ".pptx" or mime == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        return _extract_pptx(data)

    if ext == ".pdf" or mime == "application/pdf":
        return IngestResult(
            text_context="",
            attachments=[("application/pdf", data)],
            summary=f"PDF ({max(1, len(data) // 1024)} KB)",
        )

    if ext in _IMAGE_EXT_MIME or mime in _ALLOWED_IMAGE_MIMES:
        resolved = _IMAGE_EXT_MIME.get(ext, mime or "image/jpeg")
        return IngestResult(
            text_context="",
            attachments=[(resolved, data)],
            summary=f"Image {resolved.split('/')[1].upper()} ({max(1, len(data) // 1024)} KB)",
        )

    if ext in _TEXT_EXTS or mime.startswith("text/"):
        text_ctx = data.decode("utf-8", errors="replace")[:MAX_TEXT_CHARS]
        return IngestResult(text_context=text_ctx, attachments=[], summary=f"Text ({len(text_ctx)} chars)")

    raise ValueError(f"Unsupported file type {ext or mime or 'unknown'!r}. Send one of: {SUPPORTED_DESC}.")
