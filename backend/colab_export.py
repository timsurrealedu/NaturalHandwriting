"""Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles for Colab Pro training."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from .storage import Store


def strokes_to_relative_steps(strokes: list[list[dict[str, float]]]) -> list[list[float]]:
    """Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift, pressure, dt] rows."""
    steps: list[list[float]] = []
    prev_x: float | None = None
    prev_y: float | None = None
    prev_t: float | None = None

    for stroke in strokes:
        if not stroke:
            continue
        for idx, pt in enumerate(stroke):
            x = float(pt["x"])
            y = float(pt["y"])
            p = float(pt.get("p", 0.5))
            t = float(pt.get("t", 0.0))
            if prev_x is None:
                dx, dy, dt = 0.0, 0.0, 0.0
            else:
                dx = x - prev_x
                # Flip dy sign to match standard upward-positive stroke diffusion coordinates
                dy = -(y - prev_y)
                dt = max(0.0, t - (prev_t if prev_t is not None else t))
            pen_lift = 1.0 if idx == len(stroke) - 1 else 0.0
            steps.append([round(dx, 3), round(dy, 3), pen_lift, round(p, 4), round(dt, 2)])
            prev_x, prev_y, prev_t = x, y, t
    return steps


def extract_hand_perturbation_profile(stroke_sequences: list[list[list[float]]]) -> dict[str, float]:
    """Estimate personal hand speed, pressure variance, and micro-tremor from recorded strokes."""
    speeds: list[float] = []
    pressures: list[float] = []
    angle_deltas: list[float] = []

    for seq in stroke_sequences:
        prev_angle: float | None = None
        for dx, dy, lift, pressure, dt in seq:
            pressures.append(pressure)
            dist = math.hypot(dx, dy)
            if dt > 0 and dist > 0:
                speeds.append(dist / dt)
            if lift < 0.5 and dist > 0.5:
                angle = math.atan2(dy, dx)
                if prev_angle is not None:
                    diff = abs((angle - prev_angle + math.pi) % math.tau - math.pi)
                    angle_deltas.append(diff)
                prev_angle = angle
            else:
                prev_angle = None

    return {
        "mean_pressure": round(statistics.mean(pressures), 4) if pressures else 0.5,
        "pressure_std": round(statistics.pstdev(pressures), 4) if len(pressures) > 1 else 0.08,
        "median_speed": round(statistics.median(speeds), 4) if speeds else 0.11,
        "micro_tremor_rad": round(statistics.median(angle_deltas), 4) if angle_deltas else 0.06,
    }


def export_profile_for_colab(store: Store, profile_id: str, output_dir: str | Path) -> dict[str, Any]:
    """Export both recorded stroke sequences and cropped scanned line images into a Colab bundle."""
    from PIL import Image
    profile = store.get("profiles", profile_id)
    out = Path(output_dir)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    prof_dir = store.root / "profiles" / profile["id"]
    stroke_records: list[dict[str, Any]] = []
    image_records: list[dict[str, Any]] = []
    raw_sequences: list[list[list[float]]] = []

    for ref in profile.get("references", []):
        ref_id = ref["id"]
        ref_dir = prof_dir / ref_id
        label = ref.get("label", "")
        kind = ref.get("kind", "text")

        strokes_path = ref_dir / "strokes.json"
        if strokes_path.is_file():
            strokes = json.loads(strokes_path.read_text(encoding="utf-8"))
            seq = strokes_to_relative_steps(strokes)
            if seq:
                raw_sequences.append(seq)
                stroke_records.append({
                    "reference_id": ref_id,
                    "profile_id": profile["id"],
                    "kind": kind,
                    "label": label,
                    "steps": seq,
                })

        preview_path = ref_dir / "preview.png"
        if preview_path.is_file():
            with Image.open(preview_path) as img:
                bands = ref.get("bands") or [[0, img.height]]
                for b_idx, (y0, y1) in enumerate(bands):
                    y0_c = max(0, int(y0))
                    y1_c = min(img.height, int(y1))
                    if y1_c - y0_c < 4:
                        continue
                    crop_name = f"{ref_id}_line_{b_idx:02d}.png"
                    img.crop((0, y0_c, img.width, y1_c)).save(images_dir / crop_name)
                    image_records.append({
                        "reference_id": ref_id,
                        "profile_id": profile["id"],
                        "kind": kind,
                        "label": label,
                        "image_file": f"images/{crop_name}",
                        "width": img.width,
                        "height": y1_c - y0_c,
                    })

    (out / "strokes_dataset.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in stroke_records),
        encoding="utf-8",
    )
    (out / "image_lines_dataset.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in image_records),
        encoding="utf-8",
    )

    dynamics = extract_hand_perturbation_profile(raw_sequences)
    manifest = {
        "profile_id": profile["id"],
        "profile_name": profile.get("name", ""),
        "stroke_sequence_count": len(stroke_records),
        "scanned_line_count": len(image_records),
        "hand_dynamics": dynamics,
        "recommended_colab_gpu": "L4" if len(stroke_records) + len(image_records) < 1000 else "A100",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
