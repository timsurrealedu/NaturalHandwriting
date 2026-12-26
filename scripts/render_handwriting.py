#!/usr/bin/env python3
"""Cross-directory CLI for generating personal handwriting as PNG, PDF, or .slate-notebook."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.generation import Builder, slate_document, validate_spec_for_render  # noqa: E402
from backend.schema import DEFAULT_PAPER, PAPER_THEMES, page_spec  # noqa: E402
from backend.storage import Store  # noqa: E402

_REAL_BUILDER = Builder

PAGE_WIDTH = 794
PAGE_HEIGHT = 1123


def _lined_rule_ys(spacing: float) -> list[float]:
    ys: list[float] = []
    y = 74.0
    while y <= PAGE_HEIGHT - 24.0:
        ys.append(y)
        y += spacing
    return ys


def _accent_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(round(c * 0.78)))) for c in rgb)  # type: ignore[return-value]


def default_data_dir() -> Path:
    env = os.environ.get("NATURAL_HANDWRITING_DATA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / ".local" / "timothy_run"


def _has_personal_checkpoint(data_dir: Path, profile_id: str) -> bool:
    prof_ckpt = data_dir / "profiles" / profile_id / "personal_stroke_denoiser.pt"
    models_prof_ckpt = data_dir / "models" / "profiles" / profile_id / "personal_stroke_denoiser.pt"
    shared_ckpt = data_dir / "personal_stroke_denoiser.pt"
    return prof_ckpt.is_file() or models_prof_ckpt.is_file() or shared_ckpt.is_file()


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
        if (
            (data_dir / "profiles" / pid / "personal_stroke_denoiser.pt").is_file()
            or (data_dir / "models" / "profiles" / pid / "personal_stroke_denoiser.pt").is_file()
        ):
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


def _smooth_stroke_points(pts: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Subdivide curved corners via quadratic midpoint Bezier while keeping sharp corners crisp."""
    if len(pts) < 3:
        return list(pts)
    out: list[tuple[float, float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        x0, y0, v0 = pts[i - 1]
        x1, y1, v1 = pts[i]
        x2, y2, v2 = pts[i + 1]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        d1, d2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if d1 < 1e-4 or d2 < 1e-4:
            out.append(pts[i])
            continue
        dot = (dx1 * dx2 + dy1 * dy2) / (d1 * d2)
        if dot < -0.25:
            out.append(pts[i])
            continue
        m0 = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (v0 + v1))
        m1 = (0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (v1 + v2))
        steps = 4 if (d1 + d2) < 16.0 else 6
        start_s = 0 if (abs(out[-1][0] - m0[0]) > 1e-4 or abs(out[-1][1] - m0[1]) > 1e-4) else 1
        for s in range(start_s, steps + 1):
            t = s / steps
            u = 1.0 - t
            bx = u * u * m0[0] + 2.0 * u * t * x1 + t * t * m1[0]
            by = u * u * m0[1] + 2.0 * u * t * y1 + t * t * m1[1]
            bv = u * u * m0[2] + 2.0 * u * t * v1 + t * t * m1[2]
            out.append((bx, by, bv))
    out.append(pts[-1])
    return out


def render_page_png(page: dict[str, Any], out_path: Path, scale: float = 2.0) -> None:
    """Render one Slate page dict to a crisp, anti-aliased PNG matching Slate paper & pressure ink."""
    from PIL import Image, ImageDraw

    w = int(round(PAGE_WIDTH * scale))
    h = int(round(PAGE_HEIGHT * scale))
    paper = page.get("paper") or {}
    style = paper.get("style", DEFAULT_PAPER["style"])
    spacing = float(paper.get("spacing", DEFAULT_PAPER["spacing"]))
    bg_rgb = _hex_rgb(paper.get("color", DEFAULT_PAPER["color"]), (254, 244, 195))
    line_rgb = _hex_rgb(paper.get("lineColor", DEFAULT_PAPER["lineColor"]), (180, 163, 110))

    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    ss = 4 if scale <= 2.5 else 2
    render_scale = scale * ss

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
        ys = _lined_rule_ys(spacing)
        accent_rgb = _accent_rgb(line_rgb)
        x0 = int(round(52.0 * scale))
        x1 = int(round((PAGE_WIDTH - 52.0) * scale))
        for idx, y in enumerate(ys):
            yi = int(round(y * scale))
            is_top = idx == 0
            is_bottom = len(ys) > 1 and idx == len(ys) - 1
            color = accent_rgb if (is_top or is_bottom) else line_rgb
            lw = 1.15 if is_top else (0.85 if is_bottom else 0.75)
            draw.line((x0, yi, x1, yi), fill=color, width=max(1, int(round(lw * scale))))
    elif style in ("dot", "dotted"):
        dot_mask = Image.new("L", (w * ss, h * ss), 0)
        dot_draw = ImageDraw.Draw(dot_mask)
        step = spacing * render_scale
        r = max(1.0, 0.9 * render_scale)
        y = step * 0.5
        while y < h * ss:
            x = step * 0.5
            while x < w * ss:
                dot_draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
                x += step
            y += step
        dot_aa = dot_mask.resize((w, h), Image.Resampling.LANCZOS)
        img.paste(line_rgb, (0, 0), dot_aa)

    groups: dict[tuple[tuple[int, int, int], float], list[dict[str, Any]]] = {}
    for stroke in page.get("strokes") or []:
        pts = stroke.get("points") or []
        if not pts:
            continue
        ink_rgb = _hex_rgb(stroke.get("color", "#1e293b"))
        opacity = max(0.0, min(1.0, float(stroke.get("opacity", 1.0))))
        key = (ink_rgb, round(opacity, 3))
        groups.setdefault(key, []).append(stroke)

    for (ink_rgb, opacity), strokes in groups.items():
        mask = Image.new("L", (w * ss, h * ss), 0)
        mdraw = ImageDraw.Draw(mask)
        for stroke in strokes:
            pts = stroke.get("points") or []
            base_w = float(stroke.get("width", 1.8))
            raw_pts: list[tuple[float, float, float]] = []
            for pt in pts:
                px = float(pt["x"]) * render_scale
                py = float(pt["y"]) * render_scale
                pressure = float(pt.get("p", pt.get("pressure", 0.5)))
                radius = max(0.5, base_w * (0.65 + 0.70 * pressure) * render_scale)
                raw_pts.append((px, py, radius))
            scaled_pts = _smooth_stroke_points(raw_pts)

            for px, py, r in scaled_pts:
                mdraw.ellipse((px - r, py - r, px + r, py + r), fill=255)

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
                mdraw.polygon(poly, fill=255)

        aa_mask = mask.resize((w, h), Image.Resampling.LANCZOS)
        if opacity < 0.999:
            aa_mask = aa_mask.point(lambda v: int(round(v * opacity)))
        img.paste(ink_rgb, (0, 0), aa_mask)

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
        style = paper.get("style", DEFAULT_PAPER["style"])
        spacing = float(paper.get("spacing", DEFAULT_PAPER["spacing"]))
        bg = [c / 255.0 for c in _hex_rgb(paper.get("color", DEFAULT_PAPER["color"]), (254, 244, 195))]
        line_rgb = _hex_rgb(paper.get("lineColor", DEFAULT_PAPER["lineColor"]), (180, 163, 110))
        lc = [c / 255.0 for c in line_rgb]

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
                ys = _lined_rule_ys(spacing)
                ac = [c / 255.0 for c in _accent_rgb(line_rgb)]
                x0 = 52.0 * scale
                x1 = (PAGE_WIDTH - 52.0) * scale
                for idx, y in enumerate(ys):
                    py = pdf_h - y * scale
                    is_top = idx == 0
                    is_bottom = len(ys) > 1 and idx == len(ys) - 1
                    col = ac if (is_top or is_bottom) else lc
                    lw = 0.95 if is_top else (0.65 if is_bottom else 0.50)
                    cmds.append(f"{col[0]:.4f} {col[1]:.4f} {col[2]:.4f} RG {lw:.2f} w {x0:.2f} {py:.2f} m {x1:.2f} {py:.2f} l S")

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
            raw_pdf_pts = [
                (
                    float(pt["x"]) * scale,
                    pdf_h - float(pt["y"]) * scale,
                    float(pt.get("p", pt.get("pressure", 0.5))),
                )
                for pt in pts
            ]
            smooth_pts = _smooth_stroke_points(raw_pdf_pts)
            for i in range(len(smooth_pts) - 1):
                x0, y0, pr0 = smooth_pts[i]
                x1, y1, pr1 = smooth_pts[i + 1]
                pr = 0.5 * (pr0 + pr1)
                seg_w = max(0.45, 2.0 * base_w * (0.65 + 0.70 * pr))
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


def _apply_paper_overrides(data: dict[str, Any], args: argparse.Namespace) -> None:
    if args.paper_theme:
        theme = PAPER_THEMES[args.paper_theme]
        existing = data.get("paper")
        if isinstance(existing, dict):
            data["paper"] = {**existing, "color": theme["color"], "lineColor": theme["lineColor"]}
        else:
            data["paper"] = theme.copy()
    if args.paper:
        style = "dot" if args.paper == "dotted" else args.paper
        existing = data.get("paper")
        if isinstance(existing, dict):
            data["paper"] = {**existing, "style": style}
        else:
            data["paper"] = {**DEFAULT_PAPER, "style": style}


def _spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.spec:
        data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if args.layout:
            data["layout"] = args.layout
        _apply_paper_overrides(data, args)
        return page_spec(data)
    if args.stdin:
        data = json.loads(sys.stdin.read())
        if args.layout:
            data["layout"] = args.layout
        _apply_paper_overrides(data, args)
        return page_spec(data)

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

    theme = args.paper_theme or "yellow"
    base = PAPER_THEMES[theme]
    style = "dot" if args.paper == "dotted" else (args.paper or base["style"])
    return page_spec(
        {
            "title": args.title or "Handwriting Note",
            "paper": {**base, "style": style},
            "layout": args.layout or "auto",
            "blocks": blocks,
        }
    )


def _local_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _compute_colab_bundle_hash(profile_id: str, data_dir: Path) -> str:
    h = hashlib.sha256()
    h.update(profile_id.encode("utf-8"))
    for py_file in sorted((REPO_ROOT / "backend").rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        h.update(str(py_file.relative_to(REPO_ROOT)).encode("utf-8"))
        h.update(py_file.read_bytes())
    cli_file = REPO_ROOT / "scripts" / "render_handwriting.py"
    h.update(b"scripts/render_handwriting.py")
    h.update(cli_file.read_bytes())
    prof_dir = data_dir / "profiles" / profile_id
    if prof_dir.exists():
        for item in sorted(prof_dir.rglob("*")):
            if item.is_file():
                st = item.stat()
                h.update(f"p:{item.relative_to(prof_dir)}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    ckpt_path = data_dir / "models" / "profiles" / profile_id / "personal_stroke_denoiser.pt"
    if ckpt_path.is_file():
        st = ckpt_path.stat()
        h.update(f"c:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:16]


def _build_colab_runner_code(
    profile_id: str,
    stem: str,
    formats_str: str,
    scale: float,
    seed: int,
    bundle_hash: str,
    fresh_bundle: bool,
    fast_mode: bool = False,
) -> str:
    return f"""import importlib.util, json, os, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path

work = Path('/content/nh_work')
if {bool(fresh_bundle)!r}:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open('/content/nh_job.tar.gz', 'r:gz') as tf:
        tf.extractall(work)
    (work / '.bundle_hash').write_text({bundle_hash!r}, encoding='utf-8')
else:
    work.mkdir(parents=True, exist_ok=True)

missing = [pkg for mod, pkg in [('timm', 'timm'), ('nltk', 'nltk'), ('pytorch_lightning', 'pytorch-lightning'), ('PIL', 'pillow'), ('numpy', 'numpy')] if importlib.util.find_spec(mod) is None]
if missing:
    print(f'[colab] Installing missing packages: {{", ".join(missing)}}', flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed', *missing], check=True)

out_dir = work / 'out'
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
cmd = [
    sys.executable, str(work / 'scripts' / 'render_handwriting.py'),
    '--backend', 'local',
    '--data-dir', str(work / 'data'),
    '--profile', {profile_id!r},
    '--spec', str(work / 'spec.json'),
    '--formats', {formats_str!r},
    '--out-dir', str(out_dir),
    '--name', {stem!r},
    '--scale', {str(scale)!r},
    '--seed', {str(seed)!r},
    '--progress',
    '--json',
]
if {bool(fast_mode)!r}:
    cmd.append('--fast')

env = os.environ.copy()
env['NH_COLAB_REMOTE'] = '1'
env['PYTHONPATH'] = str(work)
env['NH_TORCH_HUB_DIR'] = '/content/.local/timothy_run/models/torch_hub'

t0 = time.monotonic()
last_beat = [t0]
done = threading.Event()
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

def _drain_stderr():
    assert proc.stderr is not None
    for line in proc.stderr:
        print(line, end='', flush=True)
        last_beat[0] = time.monotonic()

def _heartbeat():
    while not done.wait(5.0):
        now = time.monotonic()
        if now - last_beat[0] >= 30.0:
            print(f'[colab-heartbeat] rendering ({{int(now - t0)}}s elapsed)...', flush=True)
            last_beat[0] = now

err_t = threading.Thread(target=_drain_stderr, daemon=True)
hb_t = threading.Thread(target=_heartbeat, daemon=True)
err_t.start()
hb_t.start()
stdout_text = proc.stdout.read() if proc.stdout is not None else ''
rc = proc.wait()
done.set()
err_t.join(timeout=2.0)
hb_t.join(timeout=2.0)
if rc != 0:
    raise subprocess.CalledProcessError(rc, cmd)

(out_dir / '_result.json').write_text(stdout_text, encoding='utf-8')
with tarfile.open('/content/nh_out.tar.gz', 'w:gz') as tf:
    for item in out_dir.iterdir():
        tf.add(item, arcname=item.name)
print('COLAB_RENDER_OK', flush=True)
"""


def _render_via_colab(
    spec: dict[str, Any],
    profile: dict[str, Any],
    data_dir: Path,
    out_dir: Path,
    stem: str,
    formats: list[str],
    scale: float,
    seed: int,
    gpu: str,
    session_name: str | None,
    show_progress: bool,
    fast_mode: bool = False,
    colab_timeout: int = 1800,
) -> tuple[dict[str, Any], dict[str, Any]]:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise RuntimeError("colab CLI not found in PATH")

    profile_id = str(profile["id"])
    managed = session_name is None
    sess = session_name or f"nh-render-{uuid.uuid4().hex[:6]}"
    formats_str = ",".join(formats)
    bundle_hash = _compute_colab_bundle_hash(profile_id, data_dir)

    with tempfile.TemporaryDirectory(prefix="nh_colab_") as tmp:
        tmp_dir = Path(tmp)
        job_tar = tmp_dir / "nh_job.tar.gz"
        spec_file = tmp_dir / "spec.json"
        out_tar = tmp_dir / "nh_out.tar.gz"
        probe_py = tmp_dir / "probe_warm.py"
        runner_py = tmp_dir / "run_colab_render.py"

        spec_bytes = json.dumps(spec).encode("utf-8")
        spec_file.write_bytes(spec_bytes)

        def _run_colab(
            cmd: list[str],
            *,
            step: str,
            timeout: int,
            stdout: Any = None,
            capture_output: bool = False,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            try:
                return subprocess.run(
                    cmd,
                    stdout=stdout,
                    capture_output=capture_output,
                    text=capture_output,
                    timeout=timeout,
                    check=check,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Colab {step} timed out after {timeout}s (disconnected)") from exc

        fresh_bundle = True
        if not managed:
            probe_py.write_text(
                f"from pathlib import Path\n"
                f"h = Path('/content/nh_work/.bundle_hash')\n"
                f"p = Path('/content/nh_work/data/profiles/{profile_id}')\n"
                f"ok = h.is_file() and h.read_text(encoding='utf-8').strip() == {bundle_hash!r} and p.exists()\n"
                f"print('WARM_SESSION_READY' if ok else 'WARM_SESSION_COLD', flush=True)\n",
                encoding="utf-8",
            )
            try:
                probe = subprocess.run(
                    [colab_bin, "exec", "--timeout", "60", "-s", sess, "-f", str(probe_py)],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Colab session {sess} timed out during warm probe (disconnected)") from exc
            if probe.returncode == 0 and "WARM_SESSION_READY" in (probe.stdout or ""):
                fresh_bundle = False
                if show_progress:
                    print(f"[colab] Reusing warm session {sess} (spec-only upload).", file=sys.stderr, flush=True)

        if fresh_bundle:
            def _filter_py(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                parts = Path(ti.name).parts
                if "__pycache__" in parts or ti.name.endswith((".pyc", ".pyo")):
                    return None
                return ti

            with tarfile.open(job_tar, "w:gz") as tf:
                tf.add(REPO_ROOT / "backend", arcname="backend", filter=_filter_py)
                if (REPO_ROOT / "third_party").exists():
                    tf.add(REPO_ROOT / "third_party", arcname="third_party", filter=_filter_py)
                tf.add(REPO_ROOT / "scripts" / "render_handwriting.py", arcname="scripts/render_handwriting.py")

                ti_spec = tarfile.TarInfo("spec.json")
                ti_spec.size = len(spec_bytes)
                tf.addfile(ti_spec, io.BytesIO(spec_bytes))

                prof_dir = data_dir / "profiles" / profile_id
                if prof_dir.exists():
                    tf.add(prof_dir, arcname=f"data/profiles/{profile_id}")

                ckpt_path = data_dir / "models" / "profiles" / profile_id / "personal_stroke_denoiser.pt"
                if ckpt_path.is_file():
                    tf.add(ckpt_path, arcname=f"data/models/profiles/{profile_id}/personal_stroke_denoiser.pt")

        runner_code = _build_colab_runner_code(
            profile_id=profile_id,
            stem=stem,
            formats_str=formats_str,
            scale=scale,
            seed=seed,
            bundle_hash=bundle_hash,
            fresh_bundle=fresh_bundle,
            fast_mode=fast_mode,
        )
        runner_py.write_text(runner_code, encoding="utf-8")

        if managed:
            new_cmd = [colab_bin, "new", "-s", sess]
            if gpu and gpu.lower() != "none":
                new_cmd.extend(["--gpu", gpu])
            if show_progress:
                print(f"[colab] Provisioning session {sess} (gpu={gpu})...", file=sys.stderr, flush=True)
            _run_colab(new_cmd, step="session creation", timeout=180, stdout=sys.stderr, check=True)

        try:
            if fresh_bundle:
                if show_progress:
                    print(f"[colab] Uploading job bundle ({job_tar.stat().st_size // 1024} KB)...", file=sys.stderr, flush=True)
                _run_colab(
                    [colab_bin, "upload", "-s", sess, str(job_tar), "/content/nh_job.tar.gz"],
                    step="bundle upload",
                    timeout=180,
                    stdout=sys.stderr,
                    check=True,
                )
            else:
                if show_progress:
                    print(f"[colab] Uploading spec.json ({len(spec_bytes)} bytes)...", file=sys.stderr, flush=True)
                _run_colab(
                    [colab_bin, "upload", "-s", sess, str(spec_file), "/content/nh_work/spec.json"],
                    step="spec upload",
                    timeout=180,
                    stdout=sys.stderr,
                    check=True,
                )
            if show_progress:
                print(f"[colab] Running remote render on {sess} (timeout={colab_timeout}s)...", file=sys.stderr, flush=True)
            _run_colab(
                [colab_bin, "exec", "--timeout", str(colab_timeout), "-s", sess, "-f", str(runner_py)],
                step="remote render",
                timeout=max(120, int(colab_timeout) + 60),
                stdout=sys.stderr,
                check=True,
            )
            if show_progress:
                print("[colab] Downloading rendered outputs...", file=sys.stderr, flush=True)
            _run_colab(
                [colab_bin, "download", "-s", sess, "/content/nh_out.tar.gz", str(out_tar)],
                step="output download",
                timeout=180,
                stdout=sys.stderr,
                check=True,
            )
        finally:
            if managed:
                try:
                    subprocess.run(
                        [colab_bin, "stop", "-s", sess],
                        timeout=60,
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except subprocess.TimeoutExpired:
                    pass

        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(out_dir)

        res_file = out_dir / "_result.json"
        raw_res = res_file.read_text(encoding="utf-8")
        json_start = raw_res.find("{")
        meta = json.loads(raw_res[json_start:] if json_start >= 0 else raw_res)
        res_file.unlink(missing_ok=True)

        remote_written = meta.get("outputs") or {}
        written: dict[str, Any] = {
            "png": [str(out_dir / Path(p).name) for p in (remote_written.get("png") or [])],
            "pdf": str(out_dir / Path(remote_written["pdf"]).name) if remote_written.get("pdf") else None,
            "slate": str(out_dir / Path(remote_written["slate"]).name) if remote_written.get("slate") else None,
        }
        return written, meta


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
    parser.add_argument("--paper-theme", choices=["yellow", "white"], default=None, help="Paper color version: yellow (default, warm legal-pad style) or white")
    parser.add_argument("--paper", choices=["grid", "lined", "dotted", "blank"], default=None, help="Paper style override (quick-mode default: lined)")
    parser.add_argument("--layout", choices=["auto", "compact", "flow"], default=None, help="Page spatial layout mode (auto, compact, or flow)")
    parser.add_argument("--out-dir", default=".", help="Output directory (default: current working directory)")
    parser.add_argument("--name", help="Output filename stem (default: sanitized title)")
    parser.add_argument("--formats", default="png,pdf", help="Comma-separated formats: png,pdf,slate (default: png,pdf)")
    parser.add_argument("--scale", type=float, default=2.0, help="PNG pixel scale factor (default: 2.0)")
    parser.add_argument("--seed", type=int, default=42, help="Generation RNG seed (default: 42)")
    parser.add_argument("--backend", choices=["colab", "local"], default="colab", help="Execution backend: colab GPU by default (falls back to local), or local")
    parser.add_argument("--colab-gpu", default="T4", help="Colab GPU type when using --backend colab (default: T4; use none for CPU)")
    parser.add_argument("--colab-session", default=None, help="Optional existing Colab session name to reuse")
    parser.add_argument("--colab-timeout", type=int, default=1800, help="Colab exec timeout in seconds (default: 1800)")
    parser.add_argument("--no-local-fallback", action="store_true", help="Fail immediately if --backend colab errors instead of falling back to local CPU")
    parser.add_argument("--fast", action="store_true", help="Enable faster prose verification caps and accept passing prose in Round 1")
    parser.add_argument("--validate-only", action="store_true", help="Validate spec charset and inline math without rendering")
    parser.add_argument("--progress", action="store_true", help="Print block progress to stderr")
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

    if args.validate_only or Builder is _REAL_BUILDER:
        val_errors = validate_spec_for_render(spec, store=store, profile=profile)
        if val_errors:
            if args.json:
                print(json.dumps({"valid": False, "errors": val_errors}, indent=2))
            else:
                print("VALIDATION FAILED:", file=sys.stderr)
                for err in val_errors:
                    print(f" - {err}", file=sys.stderr)
            return 1 if args.validate_only else 2
        if args.validate_only:
            n_blocks = len(spec.get("blocks") or [])
            if args.json:
                print(json.dumps({"valid": True, "blocks": n_blocks, "errors": []}, indent=2))
            else:
                print(f"VALIDATION OK: {n_blocks} blocks, 0 unsupported tokens.")
            return 0

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    invalid_fmt = [f for f in formats if f not in ("png", "pdf", "slate")]
    if invalid_fmt:
        raise ValueError(f"Unsupported format(s): {', '.join(invalid_fmt)}. Choose png, pdf, or slate.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    stem = _sanitize_name(args.name or spec.get("title", "handwriting"))

    written: dict[str, Any] | None = None
    pages_count = 0
    total_strokes = 0
    warnings: list[Any] = []

    use_colab = (
        args.backend == "colab"
        and os.environ.get("NH_COLAB_REMOTE") != "1"
        and Builder is _REAL_BUILDER
        and not _local_cuda_available()
    )
    if use_colab:
        try:
            written, meta = _render_via_colab(
                spec=spec,
                profile=profile,
                data_dir=data_dir,
                out_dir=out_dir,
                stem=stem,
                formats=formats,
                scale=args.scale,
                seed=args.seed,
                gpu=args.colab_gpu,
                session_name=args.colab_session,
                show_progress=args.progress,
                fast_mode=args.fast,
                colab_timeout=args.colab_timeout,
            )
            pages_count = int(meta.get("pages", 0))
            total_strokes = int(meta.get("strokes", 0))
            warnings = list(meta.get("warnings") or [])
        except Exception as exc:
            if args.no_local_fallback:
                print(f"[colab] {exc}", file=sys.stderr, flush=True)
                return 3
            print(f"[colab] {exc}; falling back to local execution", file=sys.stderr, flush=True)
            written = None

    if written is None:
        last_msg = {"val": None}
        total_blocks = len(spec.get("blocks") or [])

        def _on_progress(block_index: int, message: str, _fraction: float = 0.0) -> None:
            line = f"[block {block_index + 1}/{total_blocks}] {message}"
            if line != last_msg["val"]:
                last_msg["val"] = line
                print(line, file=sys.stderr, flush=True)

        builder_kwargs: dict[str, Any] = {"seed": args.seed}
        if args.progress:
            builder_kwargs["progress"] = _on_progress
        if args.fast:
            builder_kwargs["fast_mode"] = True
        pages, _mapping, warnings = Builder(store, profile, spec, **builder_kwargs).build()
        pages_count = len(pages)
        total_strokes = sum(len(p.get("strokes") or []) for p in pages)

        written = {"png": [], "pdf": None, "slate": None}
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
        "pages": pages_count,
        "strokes": total_strokes,
        "warnings": warnings,
        "outputs": written,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Generated {pages_count} page(s), {total_strokes} strokes "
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
