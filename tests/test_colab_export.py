"""Tests for NaturalHandwriting dual-input (strokes + scans) Colab dataset exporter."""
from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from backend.colab_export import export_profile_for_colab, extract_hand_perturbation_profile, strokes_to_relative_steps
from backend.references import add_reference, new_profile
from backend.storage import Store


def _png_data_url(width: int = 80, height: int = 40) -> tuple[str, str, int, int]:
    img = Image.new("L", (width, height), color=255)
    for x in range(10, 70):
        img.putpixel((x, 20), 20)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    gray_b64 = base64.b64encode(img.tobytes()).decode("ascii")
    return data_url, gray_b64, width, height


class TestColabExport(unittest.TestCase):
    def test_relative_steps_and_perturbation_profile(self) -> None:
        strokes = [
            [{"x": 10.0, "y": 20.0, "p": 0.4, "t": 0.0}, {"x": 14.0, "y": 18.0, "p": 0.6, "t": 12.0}],
            [{"x": 20.0, "y": 22.0, "p": 0.5, "t": 25.0}],
        ]
        steps = strokes_to_relative_steps(strokes)
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0][2], 0.0)
        self.assertEqual(steps[1][2], 1.0)
        self.assertEqual(steps[1][:2], [4.0, 2.0])
        dyn = extract_hand_perturbation_profile([steps])
        self.assertGreater(dyn["mean_pressure"], 0.0)
        self.assertGreater(dyn["median_speed"], 0.0)

    def test_export_profile_exports_both_strokes_and_cropped_scans(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Store(Path(tmpdir) / "data")
            profile = new_profile(store, "Tim Test")
            data_url, gray_b64, w, h = _png_data_url()

            add_reference(
                store,
                profile["id"],
                {
                    "name": "Dual Sample",
                    "kind": "text",
                    "label": "hello",
                    "original": data_url,
                    "preview": data_url,
                    "width": w,
                    "height": h,
                    "pixels": gray_b64,
                    "strokes": [
                        [{"x": 10.0, "y": 20.0, "p": 0.45, "t": 0.0}, {"x": 30.0, "y": 20.0, "p": 0.55, "t": 20.0}]
                    ],
                },
            )

            out_dir = Path(tmpdir) / "colab_bundle"
            manifest = export_profile_for_colab(store, profile["id"], out_dir)
            self.assertEqual(manifest["stroke_sequence_count"], 1)
            self.assertEqual(manifest["scanned_line_count"], 1)
            self.assertTrue((out_dir / "strokes_dataset.jsonl").is_file())
            self.assertTrue((out_dir / "image_lines_dataset.jsonl").is_file())
            img_row = json.loads((out_dir / "image_lines_dataset.jsonl").read_text(encoding="utf-8").strip())
            self.assertTrue((out_dir / img_row["image_file"]).is_file())


if __name__ == "__main__":
    unittest.main()
