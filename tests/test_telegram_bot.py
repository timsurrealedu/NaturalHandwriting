"""Unit tests for the NaturalHandwriting OCI Telegram bot package."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bot import colab_manager, drafter, ingest, telegram_bot
from backend.storage import Store
from scripts import render_handwriting


class IngestTests(unittest.TestCase):
    def test_pdf_image_text_and_rejections(self):
        res_pdf = ingest.ingest_bytes("sheet.pdf", b"%PDF-1.4 fake", "application/pdf")
        self.assertEqual(res_pdf.attachments, [("application/pdf", b"%PDF-1.4 fake")])

        res_png = ingest.ingest_bytes("q1.png", b"\x89PNGfake")
        self.assertEqual(res_png.attachments, [("image/png", b"\x89PNGfake")])

        res_txt = ingest.ingest_bytes("notes.md", "Halo dunia".encode("utf-8"))
        self.assertEqual(res_txt.text_context, "Halo dunia")
        self.assertEqual(res_txt.attachments, [])

        with self.assertRaises(ValueError):
            ingest.ingest_bytes("empty.txt", b"")
        with self.assertRaises(ValueError):
            ingest.ingest_bytes("bad.exe", b"mz")
        with self.assertRaises(ValueError):
            ingest.ingest_bytes("huge.pdf", b"x" * (ingest.MAX_UPLOAD_BYTES + 1))

    def test_pptx_extraction_with_mock_presentation(self):
        para = SimpleNamespace(text="Slide title here")
        text_shape = SimpleNamespace(
            has_text_frame=True,
            text_frame=SimpleNamespace(paragraphs=[para]),
            has_table=False,
            shape_type=1,
        )
        row = SimpleNamespace(cells=[SimpleNamespace(text="A"), SimpleNamespace(text="B")])
        table_shape = SimpleNamespace(
            has_text_frame=False,
            has_table=True,
            table=SimpleNamespace(rows=[row]),
            shape_type=19,
        )
        pic_shape = SimpleNamespace(
            has_text_frame=False,
            has_table=False,
            shape_type=13,
            image=SimpleNamespace(content_type="image/png", blob=b"\x89PNGimg"),
        )
        slide = SimpleNamespace(
            shapes=[text_shape, table_shape, pic_shape],
            notes_slide=SimpleNamespace(notes_text_frame=SimpleNamespace(text="Speaker note")),
        )
        fake_pptx = SimpleNamespace(Presentation=lambda _bio: SimpleNamespace(slides=[slide]))
        with patch.dict(sys.modules, {"pptx": fake_pptx}):
            res = ingest.ingest_bytes("deck.pptx", b"fake-pptx-bytes")
        self.assertIn("Slide 1", res.text_context)
        self.assertIn("Slide title here", res.text_context)
        self.assertIn("A | B", res.text_context)
        self.assertIn("Speaker note", res.text_context)
        self.assertEqual(res.attachments, [("image/png", b"\x89PNGimg")])

    def test_pptx_grouped_shapes_xml_and_template_logo_deduplication(self):
        import xml.etree.ElementTree as ET

        logo_blob = b"\x89PNG" + b"L" * 8000  # repeated on every slide -> must be filtered out
        exercise_blob = b"\x89PNG" + b"E" * 9000  # unique image on last exercise slide -> must be kept!

        slides = []
        for idx in range(1, 16):
            logo_pic = SimpleNamespace(
                has_text_frame=False,
                has_table=False,
                shape_type=13,
                image=SimpleNamespace(content_type="image/png", blob=logo_blob),
            )
            shapes = [logo_pic]
            elem = None
            if idx == 15:
                inner_box = SimpleNamespace(
                    has_text_frame=True,
                    text_frame=SimpleNamespace(paragraphs=[SimpleNamespace(text="Exercise 1: Compute LCS of X and Y")]),
                    has_table=False,
                    shape_type=1,
                )
                group = SimpleNamespace(has_text_frame=False, has_table=False, shape_type=6, shapes=[inner_box])
                ex_pic = SimpleNamespace(
                    has_text_frame=False,
                    has_table=False,
                    shape_type=13,
                    image=SimpleNamespace(content_type="image/png", blob=exercise_blob),
                )
                shapes.extend([group, ex_pic])
                elem = ET.fromstring(
                    '<p:sld xmlns:p="urn:p" xmlns:m="urn:m"><m:oMath><m:t>T(n)=2T(n/2)+n</m:t></m:oMath></p:sld>'
                )
            slides.append(SimpleNamespace(shapes=shapes, _element=elem, notes_slide=None))

        fake_pptx = SimpleNamespace(Presentation=lambda _bio: SimpleNamespace(slides=slides))
        with patch.dict(sys.modules, {"pptx": fake_pptx}):
            res = ingest.ingest_bytes("lecture.pptx", b"fake-pptx")

        self.assertIn("Exercise 1: Compute LCS of X and Y", res.text_context)
        self.assertIn("T(n)=2T(n/2)+n", res.text_context)
        self.assertEqual(res.attachments, [("image/png", exercise_blob)])
        self.assertEqual(res.attachment_labels, ["Image from Slide 15 (Exercise/Assignment slide)"])
        self.assertIn("filtered 15 repeated/template logo(s)", res.summary)


class DrafterTests(unittest.TestCase):
    def test_sanitize_spec_prose_preserves_inline_math(self):
        raw = {
            "title": "Tugas — Dasar; **Bab 1**",
            "blocks": [
                {
                    "kind": "text",
                    "text": "Nilai curr_max adalah “penting” — cek $x_1 + y_2 = z$; gunakan `maxP`.",
                },
                {
                    "kind": "math",
                    "latex": "curr_max = x_1 + y_2",
                },
            ],
        }
        clean = drafter.sanitize_spec_prose(raw)
        self.assertNotIn("—", clean["title"])
        self.assertNotIn(";", clean["title"])
        self.assertNotIn("**", clean["title"])
        txt = clean["blocks"][0]["text"]
        self.assertNotIn("—", txt)
        self.assertNotIn(";", txt)
        self.assertNotIn("`", txt)
        self.assertIn("currMax", txt)
        self.assertIn("$x_1 + y_2 = z$", txt)
        self.assertEqual(clean["blocks"][1]["latex"], "curr_max = x_1 + y_2")

    def test_sanitize_removes_informal_indonesian_slang_outside_math(self):
        self.assertIn("cuma", drafter.SYSTEM_PROMPT.lower())
        self.assertIn("doang", drafter.SYSTEM_PROMPT.lower())
        self.assertIn("2902578396 Timothy Sebastian Darmawan", drafter.SYSTEM_PROMPT)
        self.assertIn("blocks[0]", drafter.SYSTEM_PROMPT)
        raw = {
            "title": "Cuma Catatan",
            "blocks": [
                {
                    "kind": "text",
                    "text": (
                        "Cuma ini doang yang nggak susah, gak perlu ribet, udah jelas banget. "
                        "Gimana kalo kita pake cara ini aja, emang bikin cepat dan cek $cuma + doang$."
                    ),
                }
            ],
        }
        clean = drafter.sanitize_spec_prose(raw)
        self.assertEqual(clean["title"], "Hanya Catatan")
        txt = clean["blocks"][0]["text"]
        self.assertIn("Hanya ini saja yang tidak susah", txt)
        self.assertIn("tidak perlu ribet, sudah jelas sangat", txt)
        self.assertIn("Bagaimana jika kita memakai cara ini saja, memang membuat cepat", txt)
        self.assertIn("$cuma + doang$", txt)

    def test_sanitize_spec_prose_preserves_multiline_pseudocode_indent(self):
        raw = {
            "title": "Pseudocode",
            "blocks": [
                {
                    "kind": "text",
                    "text": "CLIMBING-STAIRS(n)\n4 for i = 3 to n\n5     dp[i] = dp[i-1] + dp[i-2]\n    return dp[n]",
                }
            ],
        }
        clean = drafter.sanitize_spec_prose(raw)
        lines = clean["blocks"][0]["text"].split("\n")
        self.assertEqual(lines[2], "5     dp[i] = dp[i-1] + dp[i-2]")
        self.assertEqual(lines[3], "    return dp[n]")

    def test_draft_spec_auto_repairs_once_and_formats_preview(self):
        responses = [
            json.dumps({"title": "Bad Draft", "blocks": [{"kind": "bogus", "text": "x"}]}),
            json.dumps({
                "title": "Good Draft",
                "blocks": [
                    {"kind": "heading", "text": "1. Definisi"},
                    {"kind": "text", "text": "Algoritma ini berjalan cepat — nilai curr_max dihitung sekali."},
                ],
            }),
        ]
        with patch.object(drafter, "_call_gemini", side_effect=responses) as mock_call:
            spec = drafter.draft_spec("fake-key", "Explain briefly")
        self.assertEqual(mock_call.call_count, 2)
        self.assertEqual(spec["title"], "Good Draft")
        self.assertNotIn("—", spec["blocks"][1]["text"])
        self.assertIn("currMax", spec["blocks"][1]["text"])
        preview = drafter.format_spec_preview(spec, max_chars=80)
        self.assertLessEqual(len(preview), 80)

    def test_revise_spec_updates_draft(self):
        cur = {"title": "Sheet", "blocks": [{"kind": "text", "text": "Versi awal."}]}
        with patch.object(
            drafter,
            "_call_gemini",
            return_value=json.dumps({"title": "Sheet", "blocks": [{"kind": "text", "text": "Versi pendek."}]}),
        ):
            revised = drafter.revise_spec("fake-key", cur, "shorten")
        self.assertEqual(revised["blocks"][0]["text"], "Versi pendek.")


class ColabManagerTests(unittest.TestCase):
    def test_dead_session_recovers_once_and_auth_error_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = colab_manager.ColabRenderManager(
                repo_root=root,
                python_bin=sys.executable,
                data_dir=root / "data",
                session_name="nh-oci",
                idle_minutes=30,
            )
            spec = {"title": "Test", "blocks": [{"kind": "text", "text": "Hi"}]}

            cmds = []
            attempt = [0]

            def fake_run(cmd, timeout=120):
                cmds.append(cmd)
                if "sessions" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="nh-oci\n", stderr="")
                if "stop" in cmd or "new" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                attempt[0] += 1
                if attempt[0] == 1:
                    return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="Session not found")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"pages": 1, "strokes": 10, "warnings": [], "outputs": {"png": [], "pdf": None, "slate": None}}),
                    stderr="",
                )

            with (
                patch.object(mgr, "_colab_bin", return_value="/usr/bin/colab"),
                patch.object(mgr, "_run", side_effect=fake_run),
            ):
                res = mgr.render_spec(spec, out_dir=root / "out")
            self.assertEqual(res["pages"], 1)
            self.assertEqual(attempt[0], 2)
            self.assertTrue(any("new" in c for c in cmds))

            # Auth error must raise ColabAuthError immediately without retrying.
            auth_calls = [0]

            def fake_auth_fail(cmd, timeout=120):
                auth_calls[0] += 1
                return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="invalid_grant: re-authenticate")

            with (
                patch.object(mgr, "_colab_bin", return_value="/usr/bin/colab"),
                patch.object(mgr, "_run", side_effect=fake_auth_fail),
            ):
                with self.assertRaises(colab_manager.ColabAuthError):
                    mgr.render_spec(spec, out_dir=root / "out2")
            self.assertEqual(auth_calls[0], 1)

    def test_parse_renderer_json_handles_noisy_colab_stdout(self):
        noisy = (
            "[colab] Uploaded '/tmp/nh_colab/nh_job.tar.gz' to '/content/nh_job.tar.gz'\n"
            "[colab] Installing missing packages: pytorch-lightning\n"
            "FutureWarning: Importing from timm.models.helpers is deprecated\n"
            '{\n  "pages": 1,\n  "strokes": 42,\n  "outputs": {"png": ["a.png"], "pdf": "a.pdf", "slate": null}\n}\n'
        )
        parsed = colab_manager._parse_renderer_json(noisy)
        self.assertEqual(parsed["pages"], 1)
        self.assertEqual(parsed["strokes"], 42)
        self.assertEqual(parsed["outputs"]["pdf"], "a.pdf")


class FakeTelegram:
    def __init__(self):
        self.messages = []
        self.photos = []
        self.documents = []
        self.callbacks = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append((str(chat_id), text, reply_markup))

    def send_photo(self, chat_id, path, caption=""):
        self.photos.append((str(chat_id), Path(path), caption))

    def send_document(self, chat_id, path, caption="", reply_markup=None):
        self.documents.append((str(chat_id), Path(path), caption, reply_markup))

    def answer_callback(self, callback_id, text=""):
        self.callbacks.append((callback_id, text))

    def download_file(self, file_id):
        return "notes.txt", b"Q1: Jelaskan enkripsi."


class TelegramBotTests(unittest.TestCase):
    def test_allowlist_draft_revise_render_and_slate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            state_dir = root / "state"
            tg = FakeTelegram()

            class FakeColab:
                def __init__(self):
                    self.stopped = 0

                def status(self):
                    return {"session_name": "nh-oci", "active": True, "rendering": False, "idle_remaining_min": 25}

                def stop_session(self):
                    self.stopped += 1
                    return True

                def render_spec(self, spec, out_dir, paper_theme="yellow", fast=True):
                    out_dir = Path(out_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    png = out_dir / "sheet.png"
                    pdf = out_dir / "sheet.pdf"
                    slate = out_dir / "sheet.slate-notebook"
                    png.write_bytes(b"\x89PNG")
                    pdf.write_bytes(b"%PDF-1.4")
                    slate.write_text("{}", encoding="utf-8")
                    return {
                        "pages": 1,
                        "strokes": 5,
                        "warnings": [],
                        "outputs": {"png": [str(png)], "pdf": str(pdf), "slate": str(slate)},
                    }

            colab = FakeColab()
            bot = telegram_bot.HandwritingBot(
                tg=tg,
                allowed_chat_id="12345",
                gemini_api_key="fake-key",
                data_dir=data_dir,
                state_dir=state_dir,
                colab_manager=colab,
            )

            # Unauthorized chat ID must be ignored completely.
            bot.handle_update({"message": {"chat": {"id": 99999}, "text": "/status"}})
            self.assertEqual(len(tg.messages), 0)

            # Authorized /status
            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/status"}})
            self.assertIn("nh-oci", tg.messages[-1][1])

            # Document upload -> draft saved & previewed
            sample_spec = {"title": "Crypto", "layout": "auto", "paper": {"style": "lined", "spacing": 28, "color": "#fef4c3", "lineColor": "#b4a36e"}, "blocks": [{"kind": "text", "text": "Enkripsi menjaga data."}]}
            with patch.object(telegram_bot, "draft_spec", return_value=sample_spec):
                bot.handle_update({
                    "message": {
                        "chat": {"id": 12345},
                        "document": {"file_id": "f1", "file_name": "notes.txt", "mime_type": "text/plain"},
                        "caption": "Ringkas",
                    }
                })
            self.assertIn("Crypto", tg.messages[-1][1])
            self.assertIsNotNone(tg.messages[-1][2])

            # Plain text revises active draft
            revised_spec = {**sample_spec, "blocks": [{"kind": "text", "text": "Enkripsi melindungi data."}]}
            with patch.object(telegram_bot, "revise_spec", return_value=revised_spec) as mock_rev:
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "ganti menjaga jadi melindungi"}})
            mock_rev.assert_called_once()

            # Render callback delivers PNG + PDF + slate button
            bot.handle_update({
                "callback_query": {
                    "id": "cb1",
                    "data": "render:yellow",
                    "message": {"chat": {"id": 12345}},
                }
            })
            self.assertIsNotNone(bot._render_thread)
            bot._render_thread.join(timeout=5.0)
            self.assertEqual(len(tg.photos), 1)
            self.assertEqual(len(tg.documents), 1)
            slate_cb = tg.documents[0][3]["inline_keyboard"][0][0]["callback_data"]
            self.assertTrue(slate_cb.startswith("slate:"))

            # Slate button sends .slate-notebook
            bot.handle_update({
                "callback_query": {
                    "id": "cb2",
                    "data": slate_cb,
                    "message": {"chat": {"id": 12345}},
                }
            })
            self.assertEqual(len(tg.documents), 2)
            self.assertTrue(tg.documents[1][1].name.endswith(".slate-notebook"))

            # /stopgpu invokes stop_session
            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/stopgpu"}})
            self.assertEqual(colab.stopped, 1)

    def test_cli_no_local_fallback_and_models_profiles_checkpoint_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            store = Store(data_dir)
            pid = "22222222-2222-4222-8222-222222222222"
            store.put("profiles", {"id": pid, "name": "Timothy", "samples": []})
            ckpt = data_dir / "models" / "profiles" / pid / "personal_stroke_denoiser.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"ckpt")

            self.assertTrue(render_handwriting._has_personal_checkpoint(data_dir, pid))

            class DummyBuilder:
                def __init__(self, *a, **kw):
                    pass

                def build(self):
                    raise AssertionError("Should not fall back locally")

            with (
                patch.object(render_handwriting, "Builder", DummyBuilder),
                patch.object(render_handwriting, "_REAL_BUILDER", DummyBuilder),
                patch.object(render_handwriting, "_local_cuda_available", return_value=False),
                patch.object(render_handwriting, "_render_via_colab", side_effect=RuntimeError("colab failed")),
            ):
                rc = render_handwriting.main([
                    "--data-dir", str(data_dir),
                    "--title", "T",
                    "--text", "Hello",
                    "--backend", "colab",
                    "--no-local-fallback",
                    "--out-dir", str(root / "out"),
                ])
            self.assertEqual(rc, 3)

    def test_agy_backend_parsing_attachments_errors_and_conversation_resume(self):
        # 1. resolve_draft_backend("auto") picks agy when ready, else gemini
        with patch.object(drafter, "is_agy_ready", return_value=True):
            self.assertEqual(
                drafter.resolve_draft_backend("auto", "key", agy_model="gemini-helium-high"),
                ("agy", "gemini-helium-high"),
            )
        with patch.object(drafter, "is_agy_ready", return_value=False):
            self.assertEqual(
                drafter.resolve_draft_backend("auto", "key", gemini_model="gemini-2.5-flash"),
                ("gemini", "gemini-2.5-flash"),
            )

        # 2. _call_agy writes attachments into cwd, handles warning lines before JSON envelope, returns conv_id
        seen_cmds = []
        seen_files = []

        def fake_sub(cmd, cwd=None, capture_output=True, text=True, timeout=180, check=False):
            seen_cmds.append(cmd)
            seen_files.extend(sorted(p.name for p in Path(cwd).iterdir()))
            env = {"conversation_id": "conv-123", "status": "SUCCESS", "response": '{"title":"A","blocks":[{"kind":"text","text":"Hi"}]}'}
            return subprocess.CompletedProcess(cmd, 0, stdout="warning: notice\n" + json.dumps(env), stderr="")

        with (
            patch.object(drafter, "resolve_agy_bin", return_value="/usr/local/bin/agy"),
            patch.object(drafter.subprocess, "run", side_effect=fake_sub),
        ):
            txt, cid = drafter._call_agy(
                "Prompt body",
                attachments=[("image/png", b"\x89PNGtest")],
                attachment_labels=["Slide 3"],
                model="gemini-helium-high",
            )
        self.assertEqual(cid, "conv-123")
        self.assertIn('"title":"A"', txt)
        self.assertEqual(seen_files, ["attachment_01.png"])
        self.assertIn("--model", seen_cmds[0])
        self.assertIn("gemini-helium-high", seen_cmds[0])
        self.assertIn("--output-format", seen_cmds[0])
        self.assertIn("--disable-slash-commands", seen_cmds[0])
        prompt_arg = seen_cmds[0][seen_cmds[0].index("-p") + 1]
        self.assertIn("read_file", prompt_arg)
        self.assertIn("Slide 3", prompt_arg)

        # 3. _call_agy maps auth and quota failures to typed errors
        def fake_auth(_cmd, **_kw):
            return subprocess.CompletedProcess(_cmd, 1, stdout="", stderr="Error: authentication required")

        def fake_quota(_cmd, **_kw):
            return subprocess.CompletedProcess(_cmd, 1, stdout="", stderr="Error: quota limit reached (429)")

        with patch.object(drafter, "resolve_agy_bin", return_value="/usr/local/bin/agy"):
            with patch.object(drafter.subprocess, "run", side_effect=fake_auth):
                with self.assertRaises(drafter.AgyAuthError):
                    drafter._call_agy("Hi")
            with patch.object(drafter.subprocess, "run", side_effect=fake_quota):
                with self.assertRaises(drafter.RateLimitError):
                    drafter._call_agy("Hi")

        # 4. draft_spec auto-repairs & stores conv_id; revise_spec resumes then falls back cleanly on non-auth error
        call_log = []

        def fake_call_agy(prompt_text, **kw):
            call_log.append(kw.get("conversation_id"))
            n = len(call_log)
            if n == 1:
                return json.dumps({"title": "Bad", "blocks": [{"kind": "bogus", "text": "x"}]}), "conv-a"
            if n == 2:
                return json.dumps({"title": "Good", "blocks": [{"kind": "text", "text": "Halo."}]}), "conv-a"
            if n == 3:
                raise drafter.DraftError("conversation expired")
            return json.dumps({"title": "Good", "blocks": [{"kind": "text", "text": "Halo revisi."}]}), "conv-b"

        meta1: dict = {}
        meta2: dict = {}
        with patch.object(drafter, "_call_agy", side_effect=fake_call_agy):
            sp1 = drafter.draft_spec("", "Write", backend="agy", model="gemini-helium-high", meta=meta1)
            sp2 = drafter.revise_spec("", sp1, "revise", backend="agy", model="gemini-helium-high", conversation_id=meta1.get("conversation_id"), meta=meta2)
        self.assertEqual(call_log, [None, "conv-a", "conv-a", None])
        self.assertEqual(meta1["conversation_id"], "conv-a")
        self.assertEqual(meta2["conversation_id"], "conv-b")
        self.assertEqual(sp2["blocks"][0]["text"], "Halo revisi.")

    def test_bot_persists_agy_conversation_id_and_shows_drafter_status(self):
        class FakeTG:
            def __init__(self):
                self.messages = []

            def send_message(self, chat_id, text, reply_markup=None):
                self.messages.append((str(chat_id), text, reply_markup))

            def answer_callback(self, cb_id, text=""):
                pass

        class FakeColab:
            def status(self):
                return {"session_name": "nh-oci", "active": False, "rendering": False, "idle_remaining_min": None}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tg = FakeTG()
            bot = telegram_bot.HandwritingBot(
                tg=tg,
                allowed_chat_id="12345",
                gemini_api_key="",
                data_dir=root / "data",
                state_dir=root / "state",
                colab_manager=FakeColab(),
                draft_backend="agy",
                agy_model="gemini-helium-high",
            )
            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/status"}})
            self.assertIn("Drafter: agy (gemini-helium-high)", tg.messages[-1][1])

            sample = {"title": "Sheet", "blocks": [{"kind": "text", "text": "Isi awal."}]}

            def fake_draft(*_a, **kw):
                kw["meta"]["conversation_id"] = "conv-xyz"
                return sample

            seen_cids = []

            def fake_rev(*_a, **kw):
                seen_cids.append(kw.get("conversation_id"))
                kw["meta"]["conversation_id"] = "conv-xyz"
                return {**sample, "blocks": [{"kind": "text", "text": "Isi baru."}]}

            with (
                patch.object(telegram_bot, "draft_spec", side_effect=fake_draft),
                patch.object(telegram_bot, "revise_spec", side_effect=fake_rev),
            ):
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "Draft baru"}})
                self.assertEqual(bot._load_conv_id(), "conv-xyz")
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "Pendekkan"}})
                self.assertEqual(seen_cids, ["conv-xyz"])

            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/new"}})
            self.assertIsNone(bot._load_conv_id())

    def test_model_command_persistence_and_callbacks(self):
        self.assertEqual(drafter.parse_model_choice("helium"), ("agy", "gemini-helium-high"))
        self.assertEqual(drafter.parse_model_choice("neon"), ("agy", "gemini-4-neon-high"))
        self.assertEqual(drafter.parse_model_choice("auto"), ("auto", None))
        self.assertEqual(drafter.parse_model_choice("gemini"), ("gemini", None))
        self.assertEqual(drafter.parse_model_choice("gemini:gemini-3.8-flash"), ("gemini", "gemini-3.8-flash"))
        self.assertEqual(drafter.parse_model_choice("agy:carbon"), ("agy", "gemini-4-carbon-high"))
        self.assertEqual(drafter.parse_model_choice("custom-model-id"), ("agy", "custom-model-id"))
        with self.assertRaises(ValueError):
            drafter.parse_model_choice("unknown:foo")

        class FakeTG:
            def __init__(self):
                self.messages = []
                self.callbacks = []

            def send_message(self, chat_id, text, reply_markup=None):
                self.messages.append((str(chat_id), text, reply_markup))

            def answer_callback(self, cb_id, text=""):
                self.callbacks.append((cb_id, text))

        class FakeColab:
            def status(self):
                return {"session_name": "nh-oci", "active": False, "rendering": False, "idle_remaining_min": None}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tg = FakeTG()
            with patch.object(telegram_bot, "is_agy_ready", return_value=True):
                bot = telegram_bot.HandwritingBot(
                    tg=tg,
                    allowed_chat_id="12345",
                    gemini_api_key="key",
                    data_dir=root / "data",
                    state_dir=root / "state",
                    colab_manager=FakeColab(),
                    draft_backend="auto",
                )
                bot._save_draft({"title": "KeepMe", "blocks": [{"kind": "text", "text": "Hi"}]})
                bot._save_conv_id("old-conv")

                # /model shows inline picker
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/model"}})
                self.assertIn("inline_keyboard", tg.messages[-1][2])

                # /model neon switches live, clears agy_conv.txt, keeps draft.json
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/model neon"}})
                self.assertIn("gemini-4-neon-high", tg.messages[-1][1])
                self.assertIsNone(bot._load_conv_id())
                self.assertEqual(bot._load_draft()["title"], "KeepMe")

                # Restarting bot loads persisted config.json
                bot2 = telegram_bot.HandwritingBot(
                    tg=tg,
                    allowed_chat_id="12345",
                    gemini_api_key="key",
                    data_dir=root / "data",
                    state_dir=root / "state",
                    colab_manager=FakeColab(),
                    draft_backend="auto",
                )
                self.assertEqual(bot2._active_drafter(), ("agy", "gemini-4-neon-high"))

                # Inline button callback switches to Gemini REST
                bot2.handle_update({
                    "callback_query": {
                        "id": "cbm",
                        "data": "model:gemini:gemini-2.5-flash",
                        "message": {"chat": {"id": 12345}},
                    }
                })
                self.assertEqual(bot2._active_drafter(), ("gemini", "gemini-2.5-flash"))

    def test_telegram_login_flow_and_auth_error_button(self):
        import io

        class FakeTG:
            def __init__(self):
                self.messages = []

            def send_message(self, chat_id, text, reply_markup=None):
                self.messages.append((str(chat_id), text, reply_markup))

            def answer_callback(self, cb_id, text=""):
                pass

        class FakeColab:
            def status(self):
                return {"session_name": "nh-oci", "active": False, "rendering": False, "idle_remaining_min": None}

        class FakeProc:
            def __init__(self):
                self.stdin = io.StringIO()
                self._written = []
                orig_write = self.stdin.write
                def _capture(s):
                    self._written.append(s)
                    return orig_write(s)
                self.stdin.write = _capture
                self.stdout_lines = iter([
                    "Open this URL in a browser to sign in with Google:\n",
                    "  https://accounts.google.com/o/oauth2/auth?client_id=test&scope=email\n",
                    "Paste the authorization code and press Enter:\n",
                ])
                self.stdout = self
                self._rc = None
                self.terminated = False

            def __iter__(self):
                return self.stdout_lines

            def read(self):
                return "Signed in!\n"

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                if self._rc is None:
                    self._rc = 0
                return self._rc

            def terminate(self):
                self.terminated = True
                self._rc = -15

            def kill(self):
                self.terminated = True
                self._rc = -9

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tg = FakeTG()
            bot = telegram_bot.HandwritingBot(
                tg=tg,
                allowed_chat_id="12345",
                gemini_api_key="key",
                data_dir=root / "data",
                state_dir=root / "state",
                colab_manager=FakeColab(),
                draft_backend="auto",
            )

            # 1. AgyAuthError replies with Sign in button
            bot._handle_draft_error("12345", drafter.AgyAuthError("Not signed in"))
            self.assertEqual(
                tg.messages[-1][2]["inline_keyboard"][0][0]["callback_data"],
                "login:agy",
            )

            # 2. /login extracts OAuth URL; next plain-text msg goes to stdin, NOT drafter
            proc1 = FakeProc()
            with (
                patch.object(telegram_bot, "resolve_agy_bin", return_value="/home/ubuntu/.local/bin/agy"),
                patch.object(telegram_bot.subprocess, "Popen", return_value=proc1),
                patch.object(telegram_bot, "is_agy_ready", return_value=True),
                patch.object(telegram_bot, "draft_spec", side_effect=AssertionError("Must not draft during login")),
            ):
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/login"}})
                self.assertIn("https://accounts.google.com/o/oauth2/auth?client_id=test&scope=email", tg.messages[-1][1])
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "my-secret-code"}})
                self.assertEqual("".join(proc1._written), "my-secret-code\n")
                self.assertIn("Signed in to Antigravity!", tg.messages[-1][1])

            # 3. /cancel aborts pending login cleanly
            proc2 = FakeProc()
            with (
                patch.object(telegram_bot, "resolve_agy_bin", return_value="/home/ubuntu/.local/bin/agy"),
                patch.object(telegram_bot.subprocess, "Popen", return_value=proc2),
            ):
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/login"}})
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/cancel"}})
                self.assertTrue(proc2.terminated)
                self.assertIn("cancelled", tg.messages[-1][1].lower())

    def test_bot_commands_menu_registration(self):
        cmds = telegram_bot.BOT_COMMANDS
        names = [c["command"] for c in cmds]
        self.assertEqual(names, ["model", "login", "status", "new", "cancel", "stopgpu", "help"])
        for c in cmds:
            self.assertRegex(c["command"], r"^[a-z0-9_]{1,32}$")
            self.assertTrue(1 <= len(c["description"]) <= 256)

        tg = telegram_bot.TelegramClient("fake-token")
        with patch.object(tg, "_call_json", return_value=True) as mock_call:
            self.assertTrue(tg.set_my_commands(cmds))
        mock_call.assert_called_once_with("setMyCommands", {"commands": cmds}, timeout=30)

    def test_colab_warm_probe_timeout_raises_disconnected_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            pid = "33333333-3333-4333-8333-333333333333"
            (data_dir / "profiles" / pid).mkdir(parents=True)
            spec = {"title": "T", "blocks": [{"kind": "text", "text": "Hi"}]}
            profile = {"id": pid, "name": "Test"}

            def fake_run(cmd, **kwargs):
                if "probe_warm.py" in str(cmd):
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 45))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch.object(render_handwriting.shutil, "which", return_value="/usr/bin/colab"),
                patch.object(render_handwriting.subprocess, "run", side_effect=fake_run),
            ):
                with self.assertRaisesRegex(RuntimeError, r"timed out.*warm probe.*disconnected"):
                    render_handwriting._render_via_colab(
                        spec=spec,
                        profile=profile,
                        data_dir=data_dir,
                        out_dir=root / "out",
                        stem="test",
                        formats=["png"],
                        scale=2.0,
                        seed=42,
                        gpu="T4",
                        session_name="nh-oci",
                        show_progress=False,
                    )

    def test_colab_manager_timeout_recovery_elapsed_and_nonblocking_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = colab_manager.ColabRenderManager(
                repo_root=root,
                python_bin=sys.executable,
                data_dir=root / "data",
                session_name="nh-oci",
                idle_minutes=30,
            )
            self.assertEqual(mgr.colab_timeout, 600)
            spec = {"title": "T", "blocks": [{"kind": "text", "text": "Hi"}]}

            # 1. Timeout error triggers single session recycle & retry
            attempts = [0]
            seen_cmds = []

            def fake_run(cmd, timeout=120):
                seen_cmds.append(cmd)
                if "sessions" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="nh-oci\n", stderr="")
                if "stop" in cmd or "new" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                attempts[0] += 1
                if attempts[0] == 1:
                    return subprocess.CompletedProcess(cmd, 124, stdout="", stderr="Command timed out after 45s (disconnected)")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=json.dumps({"pages": 1, "strokes": 3, "warnings": [], "outputs": {"png": [], "pdf": None, "slate": None}}),
                    stderr="",
                )

            with (
                patch.object(mgr, "_colab_bin", return_value="/usr/bin/colab"),
                patch.object(mgr, "_run", side_effect=fake_run),
            ):
                res = mgr.render_spec(spec, out_dir=root / "out1")
            self.assertEqual(res["pages"], 1)
            self.assertEqual(attempts[0], 2)
            self.assertTrue(any("stop" in c for c in seen_cmds))
            self.assertTrue(any("new" in c for c in seen_cmds))
            self.assertIsNone(mgr.status()["render_elapsed_sec"])

            # 2. cancel_render and stop_session do not deadlock while a subprocess is active
            errors: list[Exception] = []
            started = threading.Event()

            orig_invoke = mgr._invoke_cli

            def slow_invoke(spec_path, out_dir, paper_theme, fast):
                started.set()
                return mgr._run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=60)

            def worker():
                try:
                    mgr.render_spec(spec, out_dir=root / "out2")
                except Exception as exc:
                    errors.append(exc)

            with (
                patch.object(mgr, "_colab_bin", return_value="/usr/bin/colab"),
                patch.object(mgr, "ensure_session", return_value=None),
                patch.object(mgr, "_invoke_cli", side_effect=slow_invoke),
            ):
                t = threading.Thread(target=worker, daemon=True)
                t.start()
                self.assertTrue(started.wait(timeout=5.0))
                # Wait briefly for Popen to register in _active_proc
                deadline = time.monotonic() + 3.0
                while mgr._active_proc is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIsNotNone(mgr._active_proc)
                st = mgr.status()
                self.assertTrue(st["rendering"])
                self.assertIsNotNone(st["render_elapsed_sec"])
                self.assertTrue(mgr.cancel_render())
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())

            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], colab_manager.ColabRenderCancelledError)
            self.assertFalse(mgr.status()["rendering"])
            self.assertIsNone(mgr.status()["render_elapsed_sec"])
            self.assertNotEqual(orig_invoke, None)

            # 3. stop_session cancels active render without deadlocking on _lock
            started2 = threading.Event()
            errors2: list[Exception] = []

            def worker2():
                try:
                    mgr.render_spec(spec, out_dir=root / "out3")
                except Exception as exc:
                    errors2.append(exc)

            def slow_invoke2(spec_path, out_dir, paper_theme, fast):
                started2.set()
                return mgr._run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=60)

            with (
                patch.object(mgr, "_colab_bin", return_value="/usr/bin/colab"),
                patch.object(mgr, "ensure_session", return_value=None),
                patch.object(mgr, "_invoke_cli", side_effect=slow_invoke2),
                patch.object(mgr, "_stop_session_unlocked", return_value=True),
            ):
                t2 = threading.Thread(target=worker2, daemon=True)
                t2.start()
                self.assertTrue(started2.wait(timeout=5.0))
                deadline = time.monotonic() + 3.0
                while mgr._active_proc is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                stop_done = threading.Event()
                stop_result = []

                def do_stop():
                    stop_result.append(mgr.stop_session())
                    stop_done.set()

                ts = threading.Thread(target=do_stop, daemon=True)
                ts.start()
                self.assertTrue(stop_done.wait(timeout=5.0))
                self.assertEqual(stop_result, [True])
                t2.join(timeout=5.0)
                self.assertFalse(t2.is_alive())
            self.assertEqual(len(errors2), 1)
            self.assertIsInstance(errors2[0], colab_manager.ColabRenderCancelledError)

    def test_status_queries_during_render_cancel_and_revise_buttons(self):
        self.assertTrue(telegram_bot._is_render_status_query("is it done yet?"))
        self.assertTrue(telegram_bot._is_render_status_query("udah selesai?"))
        self.assertTrue(telegram_bot._is_render_status_query("masih lama?"))
        self.assertFalse(telegram_bot._is_render_status_query("make section 2 shorter"))
        self.assertFalse(telegram_bot._is_render_status_query("ubah jadi lebih panjang"))

        class FakeColab:
            def __init__(self):
                self.rendering = True
                self.cancelled = 0

            def status(self):
                return {
                    "session_name": "nh-oci",
                    "active": True,
                    "rendering": self.rendering,
                    "idle_remaining_min": None,
                    "render_elapsed_sec": 125 if self.rendering else None,
                }

            def cancel_render(self):
                if not self.rendering:
                    return False
                self.cancelled += 1
                self.rendering = False
                return True

        class ExpiredCallbackTG(FakeTelegram):
            def answer_callback(self, callback_id, text=""):
                raise RuntimeError("HTTP 400: query is too old")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tg = ExpiredCallbackTG()
            colab = FakeColab()
            bot = telegram_bot.HandwritingBot(
                tg=tg,
                allowed_chat_id="12345",
                gemini_api_key="key",
                data_dir=root / "data",
                state_dir=root / "state",
                colab_manager=colab,
            )
            base_spec = {
                "title": "Demo",
                "blocks": [
                    {"kind": "text", "text": "2902578396 Timothy Sebastian Darmawan"},
                    {"kind": "text", "text": " ".join(["kata"] * 96)},
                ],
            }
            bot._save_draft(base_spec)

            # 1. Status queries during render must NOT invoke revise_spec
            with patch.object(telegram_bot, "revise_spec", side_effect=AssertionError("Must not revise")):
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "is it done yet?"}})
                self.assertIn("Still rendering", tg.messages[-1][1])
                self.assertIn("2m 5s", tg.messages[-1][1])
                self.assertEqual(tg.messages[-1][2]["inline_keyboard"][0][0]["callback_data"], "cancel_render")

                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "udah selesai?"}})
                self.assertIn("Still rendering", tg.messages[-1][1])

            # 2. Genuine revision prompt during render still calls revise_spec
            with patch.object(telegram_bot, "revise_spec", return_value=base_spec) as mock_rev:
                bot.handle_update({"message": {"chat": {"id": 12345}, "text": "make section 2 shorter"}})
            mock_rev.assert_called_once()

            # 3. /status shows elapsed and Cancel Render button
            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/status"}})
            self.assertIn("rendering (2m 5s elapsed)", tg.messages[-1][1])
            self.assertEqual(tg.messages[-1][2]["inline_keyboard"][0][0]["callback_data"], "cancel_render")

            # 4. /cancel during render cancels render but preserves draft
            bot.handle_update({"message": {"chat": {"id": 12345}, "text": "/cancel"}})
            self.assertEqual(colab.cancelled, 1)
            self.assertIn("still saved", tg.messages[-1][1])
            self.assertIsNotNone(bot._load_draft())

            # 5. cancel_render callback works even when answer_callback raises HTTP 400
            colab.rendering = True
            bot.handle_update({
                "callback_query": {
                    "id": "cb_cancel",
                    "data": "cancel_render",
                    "message": {"chat": {"id": 12345}},
                }
            })
            self.assertEqual(colab.cancelled, 2)
            self.assertIsNotNone(bot._load_draft())

            # 6. revise:shorter and revise:longer survive expired callback, send chat status, pass word targets, and report delta
            short_spec = {"title": "Demo", "blocks": [{"kind": "text", "text": " ".join(["kata"] * 65)}]}
            long_spec = {"title": "Demo", "blocks": [{"kind": "text", "text": " ".join(["kata"] * 135)}]}
            seen_instructions = []

            def fake_rev(_k, _cur, instruction, **_kw):
                seen_instructions.append(instruction)
                return short_spec if len(seen_instructions) == 1 else long_spec

            before_count = len(tg.messages)
            with patch.object(telegram_bot, "revise_spec", side_effect=fake_rev):
                bot.handle_update({
                    "callback_query": {
                        "id": "cb_short",
                        "data": "revise:shorter",
                        "message": {"chat": {"id": 12345}},
                    }
                })
                bot.handle_update({
                    "callback_query": {
                        "id": "cb_long",
                        "data": "revise:longer",
                        "message": {"chat": {"id": 12345}},
                    }
                })

            new_msgs = [m[1] for m in tg.messages[before_count:]]
            self.assertEqual(new_msgs[0], "Making draft shorter...")
            self.assertIn("Shortened (~100 -> ~65 words)", new_msgs[1])
            self.assertEqual(new_msgs[2], "Adding more detail to draft...")
            self.assertIn("Expanded (~65 -> ~135 words)", new_msgs[3])
            self.assertIn("about 65 words", seen_instructions[0])
            self.assertIn("about 105 words", seen_instructions[1])


if __name__ == "__main__":
    unittest.main()
