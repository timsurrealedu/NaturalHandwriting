"""Focused tests for engine speedups, FP16 T4 autocast, device pinning, pre-flight checks, and Colab wrapper."""
import contextlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend import marks, ocr_verifier
from backend.generation import Builder, split_word_punct_pieces, validate_spec_for_render
from backend.neural import CHARS
from backend.personal_pen import PersonalStrokePen
from backend.schema import page_spec
from backend.storage import Store
from scripts import render_handwriting


def _basic_has_sym(ch: str) -> bool:
    return ch == '.' or ch in ",'!?:;\"()[]-/+=" or (ch not in CHARS and marks.symbol_paths(ch) is not None)


class EngineFixesTests(unittest.TestCase):
    def test_autocast_ctx_selects_fp16_on_t4_and_bf16_when_supported(self):
        fake_torch = SimpleNamespace(
            float16="FP16",
            bfloat16="BF16",
            amp=SimpleNamespace(autocast=lambda dev, dtype=None: (dev, dtype)),
        )
        pen = PersonalStrokePen.__new__(PersonalStrokePen)
        pen.torch = fake_torch
        pen.device = "cuda"
        pen._amp_dtype = fake_torch.float16
        pen._use_bf16 = False
        self.assertEqual(pen._autocast_ctx(), ("cuda", "FP16"))

        pen._amp_dtype = fake_torch.bfloat16
        pen._use_bf16 = True
        self.assertEqual(pen._autocast_ctx(), ("cuda", "BF16"))

        pen.device = "cpu"
        pen._amp_dtype = None
        pen._use_bf16 = False
        self.assertIsInstance(pen._autocast_ctx(), contextlib.nullcontext)

    def test_pin_and_release_device_avoids_thrashing(self):
        moves = []
        cache_clears = [0]

        class FakeModel:
            def to(self, dev):
                moves.append(dev)
                return self

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(empty_cache=lambda: cache_clears.__setitem__(0, cache_clears[0] + 1)),
        )
        pen = PersonalStrokePen.__new__(PersonalStrokePen)
        pen.torch = fake_torch
        pen.device = "cuda"
        pen.model = FakeModel()
        pen._resident = False
        pen._on_device = False
        pen.is_luhman = True
        pen.cfg_scale = 1.7
        pen.styles = []
        pen.stats = {"total": 0, "r1_pass": 0, "r2_pass": 0, "r3_split_pass": 0, "r4_pass": 0, "fallback": []}

        pen.pin_to_device()
        self.assertEqual(moves, ["cuda"])
        # Calling _write_luhman twice while pinned must NOT move back to CPU or re-upload to CUDA.
        with (
            patch.object(ocr_verifier, "is_available", return_value=False),
            patch.object(pen, "_sample_batch", return_value=[([[0.1, 0.0, 1.0], [0.5, 0.0, 0.0]], 1.0, True)]),
        ):
            pen._write_luhman("hi", 1)
            pen._write_luhman("bye", 2)
        self.assertEqual(moves, ["cuda"])
        self.assertEqual(cache_clears[0], 0)

        # Standalone write_words_batch while pinned stays pinned.
        with (
            patch.object(ocr_verifier, "is_available", return_value=True),
            patch.object(ocr_verifier, "get_verifier", return_value=SimpleNamespace(verify_batch=lambda rows, w: [
                {"pred": w, "mean_conf": 0.99, "min_conf": 0.99, "passed": True, "exact_case": True,
                 "edit_sim": 1.0, "nar_sim": 1.0, "neatness": 0.0, "clean_pass": True}
                for _ in rows
            ])),
            patch.object(pen, "_sample_multi_word_batch", return_value={
                0: [([[0.1, 0.0, 1.0]], 1.0, True)],
                1: [([[0.1, 0.0, 1.0]], 1.0, True)],
            }),
        ):
            pen.write_words_batch([("cat", 1), ("dog", 2)])
        self.assertEqual(moves, ["cuda"])
        self.assertEqual(cache_clears[0], 0)

        pen.release_device()
        self.assertEqual(moves, ["cuda", "cpu"])
        self.assertEqual(cache_clears[0], 1)

    def test_default_hub_dir_prefers_env_and_repo_root_over_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_hub = tmp_path / "custom_hub"
            env_hub.mkdir()
            with patch.dict(os.environ, {"NH_TORCH_HUB_DIR": str(env_hub)}, clear=False):
                self.assertEqual(ocr_verifier._default_hub_dir(), env_hub.resolve())

            env_data = tmp_path / "nh_data"
            data_hub = env_data / "models" / "torch_hub"
            (data_hub / "checkpoints").mkdir(parents=True)
            (data_hub / "checkpoints" / "parseq-test.pt").write_bytes(b"pt")
            with patch.dict(os.environ, {"NH_TORCH_HUB_DIR": "", "NATURAL_HANDWRITING_DATA": str(env_data)}, clear=False):
                self.assertEqual(ocr_verifier._default_hub_dir(), data_hub.resolve())

            old_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                with patch.dict(os.environ, {"NH_TORCH_HUB_DIR": "", "NATURAL_HANDWRITING_DATA": ""}, clear=False):
                    resolved = ocr_verifier._default_hub_dir()
                    self.assertTrue(resolved.is_absolute())
                    self.assertTrue(str(resolved).startswith(str(ocr_verifier._REPO_ROOT)))
                    self.assertEqual(resolved.parts[-2:], ("models", "torch_hub"))
            finally:
                os.chdir(old_cwd)

    def test_split_word_punct_pieces_handles_two_char_ops_and_preserves_negatives(self):
        self.assertEqual(split_word_punct_pieces("==", _basic_has_sym), ([], ["=", "="], []))
        self.assertEqual(split_word_punct_pieces("<=", _basic_has_sym), ([], ["≤"], []))
        self.assertEqual(split_word_punct_pieces(">=", _basic_has_sym), ([], ["≥"], []))
        self.assertEqual(split_word_punct_pieces("!=", _basic_has_sym), ([], ["≠"], []))
        self.assertEqual(split_word_punct_pieces("->", _basic_has_sym), ([], ["→"], []))
        self.assertEqual(split_word_punct_pieces("<-", _basic_has_sym), ([], ["←"], []))
        self.assertEqual(split_word_punct_pieces("a==b", _basic_has_sym), ([], ["a", "=", "=", "b"], []))
        self.assertEqual(split_word_punct_pieces("x<=10", _basic_has_sym), ([], ["x", "≤", "10"], []))
        self.assertEqual(split_word_punct_pieces("-9,04", _basic_has_sym), ([], ["-9", ",", "04"], []))
        self.assertEqual(split_word_punct_pieces("-0.45", _basic_has_sym), ([], ["-0.45"], []))
        self.assertEqual(split_word_punct_pieces("don't", _basic_has_sym), ([], ["don", "'", "t"], []))
        self.assertEqual(split_word_punct_pieces("step).", _basic_has_sym), ([], ["step"], [")", "."]))

    def test_validate_spec_and_cli_validate_only(self):
        ok_spec = page_spec({
            "blocks": [
                {"kind": "text", "text": "Jika a == b dan x <= 10 maka i -> j serta mean x̄."},
                {"kind": "math", "latex": "curr_max = \\max(a, b)"},
            ]
        })
        self.assertEqual(validate_spec_for_render(ok_spec), [])

        bad_spec = page_spec({
            "blocks": [
                {"kind": "text", "text": "Update curr_max now and check $bad$."},
            ]
        })
        with patch("backend.math_layout.measure_latex", side_effect=ValueError("bad inline latex")):
            errs = validate_spec_for_render(bad_spec)
        self.assertTrue(any("_" in e and "curr_max" in e for e in errs), errs)
        self.assertTrue(any("inline math" in e and "bad inline latex" in e for e in errs), errs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            store = Store(data_dir)
            store.put("profiles", {"id": "11111111-1111-4111-8111-111111111111", "name": "Test", "samples": []})

            ok_path = root / "ok.json"
            ok_path.write_text(json.dumps(ok_spec), encoding="utf-8")
            rc_ok = render_handwriting.main(["--data-dir", str(data_dir), "--spec", str(ok_path), "--validate-only"])
            self.assertEqual(rc_ok, 0)

            bad_path = root / "bad.json"
            bad_path.write_text(json.dumps(bad_spec), encoding="utf-8")
            rc_bad = render_handwriting.main(["--data-dir", str(data_dir), "--spec", str(bad_path), "--validate-only"])
            self.assertEqual(rc_bad, 1)

            with patch.object(render_handwriting, "_render_via_colab") as mock_colab:
                rc_fail_fast = render_handwriting.main(["--data-dir", str(data_dir), "--spec", str(bad_path)])
            self.assertEqual(rc_fail_fast, 2)
            mock_colab.assert_not_called()

    def test_short_token_cache_reuses_three_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = {
                "id": "11111111-1111-4111-8111-111111111111",
                "name": "P",
                "references": [],
                "style": {"height": 18, "width": 1.2, "color": "#1e293b", "variation": 0.5},
            }
            spec = page_spec({"blocks": [{"kind": "text", "text": "dp dp dp dp"}]})
            b = Builder(store, profile, spec, seed=42)
            calls = []

            class FakePen:
                is_luhman = True

                def write(self, content, seed, cancel=None, progress=None, style_index=None):
                    calls.append((content, seed))
                    return [[float(len(calls)), 0.0, 1.0]]

            b.personal_pen = FakePen()
            outs = [b._run_pen("dp", i, None) for i in range(6)]
            self.assertEqual(len(calls), 3)
            self.assertEqual(outs[3], outs[0])
            self.assertEqual(outs[4], outs[1])
            self.assertEqual(outs[5], outs[2])

    def test_fast_mode_caps_round_2b_and_accepts_passing_prose(self):
        sample_calls = []

        def fake_sample(text, seeds, cfg_scale=None, steps_mult=1.0, cancel=None, progress=None, style_index=None):
            sample_calls.append((style_index, cfg_scale))
            return [([[0.1, 0.0, 1.0]], 1.0, True) for _ in seeds]

        def make_verifier(results_seq):
            idx = [0]
            def verify_batch(rows_list, target):
                out = results_seq[min(idx[0], len(results_seq) - 1)]
                idx[0] += 1
                return [out for _ in rows_list]
            return SimpleNamespace(verify_batch=verify_batch)

        fail_ver = {"pred": "xyz", "mean_conf": 0.4, "min_conf": 0.2, "passed": False,
                    "exact_case": False, "edit_sim": 0.3, "nar_sim": 0.3, "neatness": -1.0, "clean_pass": False}
        pass_ver = {"pred": "kemungkinan", "mean_conf": 0.88, "min_conf": 0.72, "passed": True,
                    "exact_case": True, "edit_sim": 1.0, "nar_sim": 1.0, "neatness": -0.2, "clean_pass": False}

        pen = PersonalStrokePen.__new__(PersonalStrokePen)
        pen.device = "cpu"
        pen._resident = True
        pen._on_device = True
        pen.is_luhman = True
        pen.cfg_scale = 1.7
        pen.fast_mode = True
        pen.styles = [object() for _ in range(8)]
        pen.stats = {"total": 0, "r1_pass": 0, "r2_pass": 0, "r3_split_pass": 0, "r4_pass": 0, "fallback": []}

        # Passing non-clean prose returns right after Round 1 in fast_mode.
        sample_calls.clear()
        with (
            patch.object(ocr_verifier, "is_available", return_value=True),
            patch.object(ocr_verifier, "get_verifier", return_value=make_verifier([pass_ver])),
            patch.object(pen, "_sample_batch", side_effect=fake_sample),
        ):
            pen._write_luhman("kemungkinan", 11)
        self.assertEqual(len(sample_calls), 1)

        # Failing 2-letter lowercase prose isolates _depth=0 Round 2b cap without triggering Round 3 split.
        # fast_mode=True: R1(1) + R2(1) + R2b(1 sweep) + R4(2) = 5 calls.
        sample_calls.clear()
        with (
            patch.object(ocr_verifier, "is_available", return_value=True),
            patch.object(ocr_verifier, "get_verifier", return_value=make_verifier([fail_ver])),
            patch.object(pen, "_sample_batch", side_effect=fake_sample),
        ):
            pen._write_luhman("ab", 11)
        self.assertEqual(len(sample_calls), 5)

        # fast_mode=False prose cap: R1(1) + R2(1) + R2b(2 sweeps, capped from 4) + R4(2) = 6 calls.
        pen.fast_mode = False
        sample_calls.clear()
        with (
            patch.object(ocr_verifier, "is_available", return_value=True),
            patch.object(ocr_verifier, "get_verifier", return_value=make_verifier([fail_ver])),
            patch.object(pen, "_sample_batch", side_effect=fake_sample),
        ):
            pen._write_luhman("ab", 11)
        self.assertEqual(len(sample_calls), 6)

    def test_colab_runner_code_and_warm_session_reuse(self):
        code = render_handwriting._build_colab_runner_code(
            profile_id="pid-1",
            stem="doc",
            formats_str="png,pdf",
            scale=2.0,
            seed=42,
            bundle_hash="abc123",
            fresh_bundle=False,
            fast_mode=True,
        )
        self.assertIn("subprocess.Popen", code)
        self.assertIn("NH_TORCH_HUB_DIR", code)
        self.assertIn("--upgrade-strategy", code)
        self.assertIn("only-if-needed", code)
        self.assertIn("--fast", code)
        self.assertIn("--progress", code)
        self.assertIn("colab-heartbeat", code)
        self.assertIn("if False:", code)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            prof_dir = data_dir / "profiles" / "pid-1"
            prof_dir.mkdir(parents=True)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if "exec" in cmd and any("probe_warm.py" in str(x) for x in cmd):
                    return subprocess.CompletedProcess(cmd, 0, stdout="WARM_SESSION_READY\n", stderr="")
                if "download" in cmd:
                    import io, tarfile
                    out_tar = Path(cmd[-1])
                    with tarfile.open(out_tar, "w:gz") as tf:
                        payload = json.dumps({"pages": 1, "strokes": 2, "warnings": [], "outputs": {"png": ["doc.png"], "pdf": None, "slate": None}}).encode()
                        ti = tarfile.TarInfo("_result.json")
                        ti.size = len(payload)
                        tf.addfile(ti, io.BytesIO(payload))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.object(render_handwriting.shutil, "which", return_value="/usr/bin/colab"),
                patch.object(render_handwriting.subprocess, "run", side_effect=fake_run),
            ):
                written, meta = render_handwriting._render_via_colab(
                    spec={"blocks": [{"kind": "text", "text": "Hi"}]},
                    profile={"id": "pid-1", "name": "P"},
                    data_dir=data_dir,
                    out_dir=out_dir,
                    stem="doc",
                    formats=["png"],
                    scale=2.0,
                    seed=42,
                    gpu="T4",
                    session_name="nh-batch",
                    show_progress=False,
                    fast_mode=True,
                    colab_timeout=1800,
                )
            self.assertEqual(meta["pages"], 1)
            self.assertEqual(len(written["png"]), 1)
            upload_cmds = [c for c in calls if "upload" in c]
            self.assertEqual(len(upload_cmds), 1)
            self.assertTrue(upload_cmds[0][-1].endswith("/content/nh_work/spec.json"))
            exec_cmds = [c for c in calls if "exec" in c and not any("probe_warm.py" in str(x) for x in c)]
            self.assertIn("1800", exec_cmds[0])


if __name__ == "__main__":
    unittest.main()
