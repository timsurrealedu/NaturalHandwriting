#!/usr/bin/env python3
"""Cross-directory CLI for generating personal handwriting as PNG, PDF, or .slate-notebook."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.generation import Builder, slate_document  # noqa: E402
from backend.schema import page_spec  # noqa: E402
from backend.storage import Store  # noqa: E402

PAGE_WIDTH = 794
PAGE_HEIGHT = 1123


def default_data_dir() -> Path:
    env = os.environ.get("NATURAL_HANDWRITING_DATA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / ".local" / "timothy_run"


def _has_personal_checkpoint(data_dir: Path, profile_id: str) -> bool:
    prof_ckpt = data_dir / "profiles" / profile_id / "personal_stroke_denoiser.pt"
    shared_ckpt = data_dir / "personal_stroke_denoiser.pt"
    return prof_ckpt.is_file() or shared_ckpt.is_file()


def list_profiles(store: Store, data_dir: Path) -> list[dict[str, Any]]:
    profiles = store.list("profiles")
    out: list[dict[str, Any]] = []
    for p in profiles:
        pid = str(p.get("id", ""))
        out.append(
            {
                "id": pid,
                "name": str(p.get("name", pid)),
                "hasPersonalCheckpoint": _has_personal_checkpoint(data_dir, pid),
                "sampleCount": len(p.get("samples", []) or []),
            }
        )
    return out


def select_profile(store: Store, data_dir: Path, selector: str | None) -> dict[str, Any]:
    profiles = store.list("profiles")
    if not profiles:
        raise RuntimeError(f"No handwriting profiles found in {data_dir}")
    if selector:
        needle = selector.strip().lower()
        for p in profiles:
            if str(p.get("id", "")).lower() == needle or str(p.get("name", "")).strip().lower() == needle:
                return p
        available = ", ".join(f"{p.get('name', '?')} ({p.get('id', '?')})" for p in profiles)
        raise RuntimeError(f"Profile {selector!r} not found. Available: {available}")
    for p in profiles:
        pid = str(p.get("id", ""))
        if (data_dir / "profiles" / pid / "personal_stroke_denoiser.pt").is_file():
            return p
    for p in profiles:
        if _has_personal_checkpoint(data_dir, str(p.get("id", ""))):
            return p
    return profiles[0]


def _hex_rgb(hex_color: str, fallback: tuple[int, int, int] = (30, 41, 59)) -> tuple[int, int, int]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback


def _blend_rgb(
    fg: tuple[int, int, int], bg: tuple[int, int, int], alpha: float
) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        int(round(fg[0] * a + bg[0] * (1.0 - a))),
        int(round(fg[1] * a + bg[1] * (1.0 - a))),
        int(round(fg[2] * a + bg[2] * (1.0 - a))),
    )


def render_page_png(page: dict[str, Any], out_path: Path, scale: float = 2.0) -> None:
    """Render one Slate page dict to a crisp PNG matching Slate paper & pressure ink."""
    from PIL import Image, ImageDraw

    w = int(round(PAGE_WIDTH * scale))
    h = int(round(PAGE_HEIGHT * scale))
    paper = page.get("paper") or {}
    style = paper.get("style", "grid")
    spacing = float(paper.get("spacing", 24))
    bg_rgb = _hex_rgb(paper.get("color", "#fcfcf9"), (252, 252, 249))
    line_rgb = _hex_rgb(paper.get("lineColor", "#dce3ec"), (220, 227, 236))

    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    if style == "grid":
        step = spacing * scale
        x = 0.0
        while x <= w:
            xi = int(round(x))
            draw.line((xi, 0, xi, h), fill=line_rgb, width=max(1, int(round(0.75 * scale))))
            x += step
        y = 0.0
        while y <= h:
            yi = int(round(y))
            draw.line((0, yi, w, yi), fill=line_rgb, width=max(1, int(round(0.75 * scale))))
            y += step
    elif style == "lined":
        y = 74.0 * scale
        step = spacing * scale
        while y <= h:
            yi = int(round(y))
            draw.line((0, yi, w, yi), fill=line_rgb, width=max(1, int(round(0.9 * scale))))
            y += step
        margin_x = int(round(52.0 * scale))
        draw.line((margin_x, 0, margin_x, h), fill=_blend_rgb((220, 120, 120), bg_rgb, 0.45), width=max(1, int(round(scale))))
    elif style == "dotted":
        step = spacing * scale
        r = max(1, int(round(0.9 * scale)))
        y = step * 0.5
        while y < h:
            x = step * 0.5
            while x < w:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=line_rgb)
                x += step
            y += step

    for stroke in page.get("strokes") or []:
        pts = stroke.get("points") or []
        if not pts:
            continue
        base_w = float(stroke.get("width", 1.8))
        opacity = float(stroke.get("opacity", 1.0))
        ink_rgb = _blend_rgb(_hex_rgb(stroke.get("color", "#1e293b")), bg_rgb, opacity)

        scaled_pts: list[tuple[float, float, float]] = []
        for pt in pts:
            px = float(pt["x"]) * scale
            py = float(pt["y"]) * scale
            pressure = float(pt.get("pressure", 0.5))
            radius = max(0.35, 0.5 * base_w * (0.45 + 0.85 * pressure) * scale)
            scaled_pts.append((px, py, radius))

        for px, py, r in scaled_pts:
            draw.ellipse((px - r, py - r, px + r, py + r), fill=ink_rgb)

        for i in range(len(scaled_pts) - 1):
            x0, y0, r0 = scaled_pts[i]
            x1, y1, r1 = scaled_pts[i + 1]
            dx = x1 - x0
            dy = y1 - y0
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue
            nx = -dy / dist
            ny = dx / dist
            poly = [
                (x0 + nx * r0, y0 + ny * r0),
                (x1 + nx * r1, y1 + ny * r1),
                (x1 - nx * r1, y1 - ny * r1),
                (x0 - nx * r0, y0 - ny * r0),
            ]
            draw.polygon(poly, fill=ink_rgb)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def export_vector_pdf(pages: list[dict[str, Any]], out_path: Path) -> None:
    """Write a clean PDF 1.4 vector file matching A4 logical dimensions (595.5 x 842.25 pt)."""
    scale = 0.75
    pdf_w = PAGE_WIDTH * scale
    pdf_h = PAGE_HEIGHT * scale

    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    page_obj_ids: list[int] = []
    pages_placeholder_id = add_obj(b"")  # id 1 reserved for /Pages

    for page in pages:
        paper = page.get("paper") or {}
        style = paper.get("style", "grid")
        spacing = float(paper.get("spacing", 24))
        bg = [c / 255.0 for c in _hex_rgb(paper.get("color", "#fcfcf9"), (252, 252, 249))]
        lc = [c / 255.0 for c in _hex_rgb(paper.get("lineColor", "#dce3ec"), (220, 227, 236))]

        cmds: list[str] = [
            f"{bg[0]:.4f} {bg[1]:.4f} {bg[2]:.4f} rg",
            f"0 0 {pdf_w:.2f} {pdf_h:.2f} re f",
        ]

        if style in ("grid", "lined"):
            cmds.append(f"{lc[0]:.4f} {lc[1]:.4f} {lc[2]:.4f} RG 0.50 w")
            if style == "grid":
                x = 0.0
                while x <= PAGE_WIDTH:
                    px = x * scale
                    cmds.append(f"{px:.2f} 0 m {px:.2f} {pdf_h:.2f} l S")
                    x += spacing
                y = 0.0
                while y <= PAGE_HEIGHT:
                    py = pdf_h - y * scale
                    cmds.append(f"0 {py:.2f} m {pdf_w:.2f} {py:.2f} l S")
                    y += spacing
            else:
                y = 74.0
                while y <= PAGE_HEIGHT:
                    py = pdf_h - y * scale
                    cmds.append(f"0 {py:.2f} m {pdf_w:.2f} {py:.2f} l S")
                    y += spacing
                mx = 52.0 * scale
                cmds.append(f"0.88 0.58 0.58 RG 0.70 w {mx:.2f} 0 m {mx:.2f} {pdf_h:.2f} l S")

        cmds.append("1 J 1 j")
        for stroke in page.get("strokes") or []:
            pts = stroke.get("points") or []
            if not pts:
                continue
            ink = [c / 255.0 for c in _hex_rgb(stroke.get("color", "#1e293b"))]
            base_w = float(stroke.get("width", 1.8)) * scale
            cmds.append(f"{ink[0]:.4f} {ink[1]:.4f} {ink[2]:.4f} RG")
            if len(pts) == 1:
                x0 = float(pts[0]["x"]) * scale
                y0 = pdf_h - float(pts[0]["y"]) * scale
                cmds.append(f"{base_w:.2f} w {x0:.2f} {y0:.2f} m {x0:.2f} {y0:.2f} l S")
                continue
            for i in range(len(pts) - 1):
                p0, p1 = pts[i], pts[i + 1]
                pr = 0.5 * (float(p0.get("pressure", 0.5)) + float(p1.get("pressure", 0.5)))
                seg_w = max(0.3, base_w * (0.45 + 0.85 * pr))
                x0 = float(p0["x"]) * scale
                y0 = pdf_h - float(p0["y"]) * scale
                x1 = float(p1["x"]) * scale
                y1 = pdf_h - float(p1["y"]) * scale
                cmds.append(f"{seg_w:.2f} w {x0:.2f} {y0:.2f} m {x1:.2f} {y1:.2f} l S")

        stream_raw = "\n".join(cmds).encode("ascii")
        stream_comp = zlib.compress(stream_raw)
        content_id = add_obj(
            f"<< /Length {len(stream_comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + stream_comp
            + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_placeholder_id} 0 R "
                f"/MediaBox [0 0 {pdf_w:.2f} {pdf_h:.2f}] /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_obj_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[pages_placeholder_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder_id} 0 R >>".encode("ascii"))

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))


def _sanitize_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw or "").strip()).strip("-.")
    return cleaned or "handwriting"


def _spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.spec:
        raw = Path(args.spec).read_text(encoding="utf-8")
        return page_spec(json.loads(raw))
    if args.stdin:
        raw = sys.stdin.read()
        return page_spec(json.loads(raw))

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text and not args.title:
        raise ValueError("Provide --spec, --stdin, --text, --text-file, or --title.")

    blocks: list[dict[str, Any]] = []
    if args.title:
        blocks.append({"kind": "heading", "text": args.title})
    if text:
        for para in [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]:
            blocks.append({"kind": "text", "text": para})

    return page_spec(
        {
            "title": args.title or "Handwriting Note",
            "paper": {
                "style": args.paper,
                "spacing": 24,
                "color": "#fcfcf9",
                "lineColor": "#dce3ec",
            },
            "blocks": blocks,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render personal handwriting to PNG, vector PDF, and/or .slate-notebook."
    )
    parser.add_argument("--data-dir", help="Profile & model data directory (default: $NATURAL_HANDWRITING_DATA or .local/timothy_run)")
    parser.add_argument("--profile", help="Profile ID or name (default: auto-selects profile with personal checkpoint)")
    parser.add_argument("--list-profiles", action="store_true", help="List available profiles and exit")
    parser.add_argument("--spec", help="Path to JSON PageSpec file")
    parser.add_argument("--stdin", action="store_true", help="Read JSON PageSpec from stdin")
    parser.add_argument("--title", help="Quick-mode document heading/title")
    parser.add_argument("--text", help="Quick-mode body text (paragraphs separated by blank lines)")
    parser.add_argument("--text-file", help="Quick-mode body text read from a UTF-8 file")
    parser.add_argument("--paper", choices=["grid", "lined", "dotted", "blank"], default="grid", help="Quick-mode paper style")
    parser.add_argument("--out-dir", default=".", help="Output directory (default: current working directory)")
    parser.add_argument("--name", help="Output filename stem (default: sanitized title)")
    parser.add_argument("--formats", default="png,pdf", help="Comma-separated formats: png,pdf,slate (default: png,pdf)")
    parser.add_argument("--scale", type=float, default=2.0, help="PNG pixel scale factor (default: 2.0)")
    parser.add_argument("--seed", type=int, default=42, help="Generation RNG seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON result")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else default_data_dir()
    store = Store(data_dir)

    if args.list_profiles:
        profs = list_profiles(store, data_dir)
        if args.json:
            print(json.dumps({"dataDir": str(data_dir), "profiles": profs}, indent=2))
        else:
            for p in profs:
                ckpt = "personal_pt" if p["hasPersonalCheckpoint"] else "no_personal_pt"
                print(f"{p['id']}\t{p['name']}\t{ckpt}\tsamples={p['sampleCount']}")
        return 0

    spec = _spec_from_args(args)
    profile = select_profile(store, data_dir, args.profile)
    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    invalid_fmt = [f for f in formats if f not in ("png", "pdf", "slate")]
    if invalid_fmt:
        raise ValueError(f"Unsupported format(s): {', '.join(invalid_fmt)}. Choose png, pdf, or slate.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    stem = _sanitize_name(args.name or spec.get("title", "handwriting"))

    pages, _mapping, warnings = Builder(store, profile, spec, seed=args.seed).build()
    total_strokes = sum(len(p.get("strokes") or []) for p in pages)

    written: dict[str, Any] = {"png": [], "pdf": None, "slate": None}
    if "png" in formats:
        for idx, page in enumerate(pages, start=1):
            suffix = f"_p{idx}" if len(pages) > 1 else ""
            png_path = out_dir / f"{stem}{suffix}.png"
            render_page_png(page, png_path, scale=args.scale)
            written["png"].append(str(png_path))

    if "pdf" in formats:
        pdf_path = out_dir / f"{stem}.pdf"
        export_vector_pdf(pages, pdf_path)
        written["pdf"] = str(pdf_path)

    if "slate" in formats:
        slate_path = out_dir / f"{stem}.slate-notebook"
        now_ms = int(time.time() * 1000)
        doc = slate_document(
            {
                "id": str(uuid.uuid4()),
                "title": spec["title"],
                "kind": "notebook",
                "folderId": None,
                "content": "",
                "pages": pages,
                "createdAt": now_ms,
                "updatedAt": now_ms,
                "openedAt": now_ms,
                "revision": 1,
                "starred": False,
                "trashedAt": None,
                "tags": [],
            }
        )
        slate_path.parent.mkdir(parents=True, exist_ok=True)
        slate_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        written["slate"] = str(slate_path)

    result = {
        "profileId": profile.get("id"),
        "profileName": profile.get("name"),
        "pages": len(pages),
        "strokes": total_strokes,
        "warnings": warnings,
        "outputs": written,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Generated {len(pages)} page(s), {total_strokes} strokes "
            f"(profile={result['profileName']}, warnings={len(warnings)}):"
        )
        for p in written["png"]:
            print(f"  PNG: {p}")
        if written["pdf"]:
            print(f"  PDF: {written['pdf']}")
        if written["slate"]:
            print(f"  SLATE: {written['slate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
