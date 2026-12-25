"""Lightweight attachment ingestion (.pptx, .pdf, images, text) with zero LibreOffice/OCR deps."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
from pathlib import Path
import re
import xml.etree.ElementTree as ET

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PPTX_IMAGES = 16
MAX_PPTX_IMAGE_BYTES = 4 * 1024 * 1024
MIN_PPTX_CONTENT_IMAGE_BYTES = 6 * 1024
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

_EXERCISE_KEYWORDS_RE = re.compile(
    r"\b(exercise|exercises|latihan|tugas|soal|problem|problems|quiz|assignment|question|questions|case|kerjakan|hitung|buatlah|implement|practice)\b",
    flags=re.IGNORECASE,
)


@dataclass
class IngestResult:
    text_context: str = ""
    attachments: list[tuple[str, bytes]] = field(default_factory=list)
    attachment_labels: list[str] = field(default_factory=list)
    summary: str = ""


def _iter_shapes(shapes):
    """Recursively yield shapes, descending into grouped shapes so callouts/boxes are never missed."""
    for shape in shapes:
        yield shape
        nested = getattr(shape, "shapes", None)
        if nested is not None:
            try:
                yield from _iter_shapes(nested)
            except Exception:
                pass


def _extract_xml_texts(elem) -> list[str]:
    """Extract DrawingML (<a:t>) and Office Math OMML (<m:t>) text runs from an XML element."""
    if elem is None:
        return []
    out: list[str] = []
    try:
        # Walk paragraphs (<a:p> / <m:oMath>) so runs on the same line stay joined cleanly.
        for node in elem.iter():
            tag = node.tag.split("}")[-1] if isinstance(node.tag, str) else ""
            if tag in ("p", "oMath"):
                runs = []
                for child in node.iter():
                    ctag = child.tag.split("}")[-1] if isinstance(child.tag, str) else ""
                    if ctag == "t" and child.text:
                        runs.append(child.text)
                joined = "".join(runs).strip()
                if joined:
                    out.append(joined)
    except Exception:
        return []
    return out


def _extract_smartart_texts(slide) -> list[str]:
    """Read linked SmartArt diagram XML parts (ppt/diagrams/data*.xml) when present on a slide."""
    out: list[str] = []
    part = getattr(slide, "part", None)
    rels = getattr(part, "rels", None)
    if not rels:
        return out
    try:
        rel_values = rels.values() if hasattr(rels, "values") else rels
        for rel in rel_values:
            reltype = str(getattr(rel, "reltype", "") or "").lower()
            if "diagramdata" not in reltype and "diagram" not in reltype:
                continue
            target = getattr(rel, "target_part", None)
            blob = getattr(target, "blob", None)
            if not blob:
                continue
            root = ET.fromstring(blob)
            out.extend(_extract_xml_texts(root))
    except Exception:
        pass
    return out


def _extract_pptx(data: bytes) -> IngestResult:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    slide_chunks: list[str] = []
    slide_is_exercise: dict[int, bool] = {}
    # Collect all candidate images first so we can deduplicate template logos across slides.
    raw_images: list[tuple[int, str, str, bytes]] = []  # (slide_idx, sha256, mime, blob)
    hash_slide_sets: dict[str, set[int]] = {}
    skipped_images = 0

    for s_idx, slide in enumerate(prs.slides, start=1):
        lines: list[str] = [f"=== Slide {s_idx} ==="]
        seen_lines: set[str] = set()

        def _add_line(txt: str) -> None:
            norm = re.sub(r"\s+", " ", (txt or "").strip())
            if norm and norm not in seen_lines:
                seen_lines.add(norm)
                lines.append(norm)

        for shape in _iter_shapes(slide.shapes):
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    _add_line(para.text)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                    if any(cells):
                        _add_line(" | ".join(cells))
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
                digest = hashlib.sha256(blob).hexdigest()
                hash_slide_sets.setdefault(digest, set()).add(s_idx)
                raw_images.append((s_idx, digest, ctype, blob))

        # Capture any XML/OMML math or SmartArt text not exposed via shape.text_frame.
        for extra in _extract_xml_texts(getattr(slide, "_element", None)):
            _add_line(extra)
        for extra in _extract_smartart_texts(slide):
            _add_line(extra)

        try:
            notes = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            notes = ""
        if notes:
            _add_line(f"[Notes] {notes}")

        joined_slide = "\n".join(lines)
        slide_is_exercise[s_idx] = bool(_EXERCISE_KEYWORDS_RE.search(joined_slide))
        if len(lines) > 1:
            slide_chunks.append(joined_slide)

    # Filter out repeated slide-template logos/watermarks (appearing on >=3 slides) and tiny icons,
    # while keeping small images in tiny decks (<3 slides) so single-slide mock/test decks still work.
    total_slides = len(prs.slides)
    filtered_logos = 0
    unique_candidates: list[tuple[int, str, bytes]] = []
    seen_hashes: set[str] = set()
    for s_idx, digest, ctype, blob in raw_images:
        if digest in seen_hashes:
            filtered_logos += 1
            continue
        if total_slides >= 3 and (len(hash_slide_sets.get(digest, ())) >= 3 or len(blob) < MIN_PPTX_CONTENT_IMAGE_BYTES):
            filtered_logos += 1
            seen_hashes.add(digest)
            continue
        seen_hashes.add(digest)
        unique_candidates.append((s_idx, ctype, blob))

    # If more than MAX_PPTX_IMAGES remain, prioritize exercise slides and later slides (where assignments usually live).
    if len(unique_candidates) > MAX_PPTX_IMAGES:
        prioritized = sorted(
            unique_candidates,
            key=lambda item: (1 if slide_is_exercise.get(item[0], False) else 0, item[0]),
            reverse=True,
        )[:MAX_PPTX_IMAGES]
        skipped_images += len(unique_candidates) - len(prioritized)
        chosen = sorted(prioritized, key=lambda item: item[0])
    else:
        chosen = unique_candidates

    images = [(ctype, blob) for _, ctype, blob in chosen]
    labels = [
        f"Image from Slide {s_idx}" + (" (Exercise/Assignment slide)" if slide_is_exercise.get(s_idx) else "")
        for s_idx, _, _ in chosen
    ]

    text_ctx = "\n\n".join(slide_chunks)[:MAX_TEXT_CHARS]
    note_parts = [f"{total_slides} slide(s)", f"{len(text_ctx)} chars"]
    if images:
        note_parts.append(f"{len(images)} unique image(s)")
    if filtered_logos:
        note_parts.append(f"filtered {filtered_logos} repeated/template logo(s)")
    if skipped_images:
        note_parts.append(f"{skipped_images} skipped image(s)")
    return IngestResult(
        text_context=text_ctx,
        attachments=images,
        attachment_labels=labels,
        summary=", ".join(note_parts),
    )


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
            attachment_labels=[f"Attached PDF: {filename}"],
            summary=f"PDF ({max(1, len(data) // 1024)} KB)",
        )

    if ext in _IMAGE_EXT_MIME or mime in _ALLOWED_IMAGE_MIMES:
        resolved = _IMAGE_EXT_MIME.get(ext, mime or "image/jpeg")
        return IngestResult(
            text_context="",
            attachments=[(resolved, data)],
            attachment_labels=[f"Attached image: {filename}"],
            summary=f"Image {resolved.split('/')[1].upper()} ({max(1, len(data) // 1024)} KB)",
        )

    if ext in _TEXT_EXTS or mime.startswith("text/"):
        text_ctx = data.decode("utf-8", errors="replace")[:MAX_TEXT_CHARS]
        return IngestResult(text_context=text_ctx, attachments=[], attachment_labels=[], summary=f"Text ({len(text_ctx)} chars)")

    raise ValueError(f"Unsupported file type {ext or mime or 'unknown'!r}. Send one of: {SUPPORTED_DESC}.")
