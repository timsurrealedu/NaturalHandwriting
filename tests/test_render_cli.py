import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.storage import Store
from scripts import render_handwriting


def _fake_pages(paper_style: str = "grid") -> list[dict]:
    return [
        {
            "id": "page-1",
            "paper": {
                "style": paper_style,
                "spacing": 24,
                "color": "#fcfcf9",
                "lineColor": "#dce3ec",
            },
            "strokes": [
                {
                    "id": "s-1",
                    "color": "#1e293b",
                    "width": 1.8,
                    "opacity": 1.0,
                    "points": [
                        {"x": 80.0, "y": 100.0, "pressure": 0.4, "t": 0},
                        {"x": 140.0, "y": 102.0, "pressure": 0.65, "t": 20},
                        {"x": 180.0, "y": 115.0, "pressure": 0.5, "t": 40},
                    ],
                }
            ],
        }
    ]


class FakeBuilder:
    last_spec = None
    last_seed = None

    def __init__(self, store, profile, spec, seed=42):
        FakeBuilder.last_spec = spec
        FakeBuilder.last_seed = seed
        self.spec = spec

    def build(self):
        return _fake_pages(self.spec["paper"]["style"]), {}, []


class RenderCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.store = Store(self.data_dir)
        self.prof_a_id = "11111111-1111-4111-8111-111111111111"
        self.prof_b_id = "22222222-2222-4222-8222-222222222222"
        self.store.put(
            "profiles",
            {
                "id": self.prof_a_id,
                "name": "Default Profile",
                "samples": [],
            },
        )
        self.store.put(
            "profiles",
            {
                "id": self.prof_b_id,
                "name": "Timothy V14",
                "samples": [{"id": "s1"}],
            },
        )
        ckpt_dir = self.data_dir / "profiles" / self.prof_b_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "personal_stroke_denoiser.pt").write_bytes(b"ckpt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_profiles_and_auto_select(self):
        profiles = render_handwriting.list_profiles(self.store, self.data_dir)
        self.assertEqual(len(profiles), 2)
        by_id = {p["id"]: p for p in profiles}
        self.assertFalse(by_id[self.prof_a_id]["hasPersonalCheckpoint"])
        self.assertTrue(by_id[self.prof_b_id]["hasPersonalCheckpoint"])
        selected = render_handwriting.select_profile(self.store, self.data_dir, None)
        self.assertEqual(selected["id"], self.prof_b_id)

    def test_quick_text_renders_png_pdf_and_unwrapped_slate(self):
        out_dir = self.root / "out_quick"
        with patch.object(render_handwriting, "Builder", FakeBuilder):
            rc = render_handwriting.main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "--title",
                    "Quick Note",
                    "--text",
                    "First paragraph.\n\nSecond paragraph.",
                    "--paper",
                    "lined",
                    "--formats",
                    "png,pdf,slate",
                    "--out-dir",
                    str(out_dir),
                    "--name",
                    "quick_note",
                    "--seed",
                    "7",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(FakeBuilder.last_seed, 7)
        self.assertEqual([b["kind"] for b in FakeBuilder.last_spec["blocks"]], ["heading", "text", "text"])

        png_path = out_dir / "quick_note.png"
        pdf_path = out_dir / "quick_note.pdf"
        slate_path = out_dir / "quick_note.slate-notebook"
        self.assertTrue(png_path.is_file())
        self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG"))
        self.assertTrue(pdf_path.is_file())
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-1.4"))

        slate_doc = json.loads(slate_path.read_text(encoding="utf-8"))
        self.assertEqual(slate_doc["title"], "Quick Note")
        self.assertEqual(slate_doc["kind"], "notebook")
        self.assertIn("pages", slate_doc)
        self.assertNotIn("manifest", slate_doc)

    def test_spec_json_mode_from_external_cwd(self):
        spec_path = self.root / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "title": "Plot Spec",
                    "paper": {"style": "grid", "spacing": 24},
                    "blocks": [{"kind": "plot", "expression": "2*x + 1", "xMin": -4, "xMax": 4}],
                }
            ),
            encoding="utf-8",
        )
        out_dir = self.root / "out_spec"
        with patch.object(render_handwriting, "Builder", FakeBuilder):
            rc = render_handwriting.main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "--spec",
                    str(spec_path),
                    "--formats",
                    "png",
                    "--out-dir",
                    str(out_dir),
                    "--name",
                    "math_spec",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "math_spec.png").is_file())

        # Subprocess smoke check from temp CWD to verify sys.path bootstrapping
        repo_script = Path(__file__).resolve().parents[1] / "scripts" / "render_handwriting.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_script),
                "--data-dir",
                str(self.data_dir),
                "--list-profiles",
                "--json",
            ],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(len(payload["profiles"]), 2)

    def test_render_page_png_antialiasing_and_pressure_key(self):
        from PIL import Image

        page = {
            "id": "aa-page",
            "paper": {"style": "dot", "spacing": 24, "color": "#fcfcf9", "lineColor": "#dce3ec"},
            "strokes": [
                {
                    "id": "diag",
                    "color": "#1e293b",
                    "width": 1.6,
                    "opacity": 1.0,
                    "points": [
                        {"x": 40.0, "y": 40.0, "p": 0.2, "t": 0},
                        {"x": 85.0, "y": 65.0, "p": 0.9, "t": 20},
                        {"x": 130.0, "y": 55.0, "p": 0.5, "t": 40},
                    ],
                }
            ],
        }
        out_png = self.root / "aa.png"
        render_handwriting.render_page_png(page, out_png, scale=2.0)
        img = Image.open(out_png)
        crop = img.crop((70, 70, 270, 145))
        colors = {crop.getpixel((x, y)) for x in range(crop.width) for y in range(crop.height)}
        bg = (252, 252, 249)
        ink = (30, 41, 59)
        midtones = [c for c in colors if c != bg and c != ink]
        self.assertGreater(len(midtones), 4)

    def test_colab_default_falls_back_to_local(self):
        class FakeBuilder:
            def __init__(self, store, profile, spec, seed=42):
                self.spec = spec

            def build(self):
                return _fake_pages(), [], []

        out_dir = self.root / "out_fallback"
        with (
            patch.object(render_handwriting, "Builder", FakeBuilder),
            patch.object(render_handwriting, "_REAL_BUILDER", FakeBuilder),
            patch.object(render_handwriting, "_local_cuda_available", return_value=False),
            patch.object(render_handwriting, "_render_via_colab", side_effect=RuntimeError("no colab")),
        ):
            rc = render_handwriting.main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "--title",
                    "Fallback Note",
                    "--text",
                    "Hello",
                    "--formats",
                    "png",
                    "--out-dir",
                    str(out_dir),
                    "--name",
                    "fallback_note",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "fallback_note.png").is_file())


if __name__ == "__main__":
    unittest.main()
