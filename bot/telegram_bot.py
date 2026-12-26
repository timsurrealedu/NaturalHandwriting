"""Private Telegram bot for drafting (timmy-voice + Gemini) and rendering (warm Colab T4) sheets."""
from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

from backend.storage import Store
from scripts.render_handwriting import default_data_dir, select_profile
from .colab_manager import ColabAuthError, ColabRenderCancelledError, ColabRenderManager
from .drafter import (
    AgyAuthError,
    DEFAULT_AGY_MODEL,
    DEFAULT_GEMINI_MODEL,
    DraftError,
    RateLimitError,
    _count_words,
    draft_spec,
    format_spec_preview,
    is_agy_ready,
    parse_model_choice,
    resolve_agy_bin,
    resolve_draft_backend,
    revise_spec,
)
from .ingest import SUPPORTED_DESC, ingest_bytes

MAX_SAVED_JOBS = 10


def _multipart_encode(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"----nhbot-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, val in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    for name, (filename, content, ctype) in files.items():
        safe_name = filename.replace('"', "_")
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; filename="{safe_name}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class TelegramClient:
    def __init__(self, token: str):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required.")
        self._token = token
        self._base = f"https://api.telegram.org/bot{token}"
        self._file_base = f"https://api.telegram.org/file/bot{token}"

    def _call_json(self, method: str, payload: dict[str, Any], timeout: int = 60) -> Any:
        req = urllib.request.Request(
            f"{self._base}/{method}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {body.get('description', 'unknown error')}")
        return body.get("result")

    def _call_multipart(
        self,
        method: str,
        fields: dict[str, str],
        files: dict[str, tuple[str, bytes, str]],
        timeout: int = 120,
    ) -> Any:
        data, ctype = _multipart_encode(fields, files)
        req = urllib.request.Request(
            f"{self._base}/{method}",
            data=data,
            headers={"Content-Type": ctype},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {body.get('description', 'unknown error')}")
        return body.get("result")

    def get_updates(self, offset: int, timeout: int = 30) -> list[dict[str, Any]]:
        return self._call_json(
            "getUpdates",
            {"offset": offset, "timeout": timeout, "allowed_updates": ["message", "callback_query"]},
            timeout=timeout + 15,
        ) or []

    def send_message(self, chat_id: str | int, text: str, reply_markup: dict[str, Any] | None = None) -> Any:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text[:4090]}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return self._call_json("sendMessage", payload)

    def answer_callback(self, callback_id: str, text: str = "") -> Any:
        payload: dict[str, Any] = {"callback_query_id": callback_id}
        if text:
            payload["text"] = text[:190]
        return self._call_json("answerCallbackQuery", payload, timeout=15)

    def set_my_commands(self, commands: list[dict[str, str]]) -> Any:
        return self._call_json("setMyCommands", {"commands": commands}, timeout=30)

    def send_photo(self, chat_id: str | int, path: Path, caption: str = "") -> Any:
        ctype = mimetypes.guess_type(path.name)[0] or "image/png"
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:1000]
        return self._call_multipart("sendPhoto", fields, {"photo": (path.name, path.read_bytes(), ctype)})

    def send_document(
        self,
        chat_id: str | int,
        path: Path,
        caption: str = "",
        reply_markup: dict[str, Any] | None = None,
    ) -> Any:
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:1000]
        if reply_markup is not None:
            fields["reply_markup"] = json.dumps(reply_markup)
        return self._call_multipart("sendDocument", fields, {"document": (path.name, path.read_bytes(), ctype)})

    def download_file(self, file_id: str, max_bytes: int = 20 * 1024 * 1024) -> tuple[str, bytes]:
        info = self._call_json("getFile", {"file_id": file_id}, timeout=30)
        file_path = str(info.get("file_path") or "")
        if not file_path:
            raise RuntimeError("Telegram returned empty file_path.")
        url = f"{self._file_base}/{urllib.parse.quote(file_path)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("File exceeds 20 MB Telegram bot limit.")
        return Path(file_path).name, data


def _draft_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": "Render Yellow", "callback_data": "render:yellow"},
                {"text": "Render White", "callback_data": "render:white"},
            ],
            [
                {"text": "Shorter", "callback_data": "revise:shorter"},
                {"text": "More Detail", "callback_data": "revise:longer"},
                {"text": "Cancel", "callback_data": "cancel"},
            ],
        ]
    }


def _slate_keyboard(job_id: str) -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": "Send .slate-notebook", "callback_data": f"slate:{job_id}"}]]}


def _model_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": "Helium High", "callback_data": "model:agy:gemini-helium-high"},
                {"text": "Helium Med", "callback_data": "model:agy:gemini-helium-medium"},
            ],
            [
                {"text": "Neon High", "callback_data": "model:agy:gemini-4-neon-high"},
                {"text": "Carbon High", "callback_data": "model:agy:gemini-4-carbon-high"},
            ],
            [
                {"text": "Hydrogen High", "callback_data": "model:agy:gemini-4-hydrogen-high"},
                {"text": "Gemini REST", "callback_data": f"model:gemini:{DEFAULT_GEMINI_MODEL}"},
            ],
            [
                {"text": "Auto (Pro/Fallback)", "callback_data": "model:auto:"},
            ],
        ]
    }


def _login_keyboard() -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": "Sign in to Antigravity", "callback_data": "login:agy"}]]}


def _cancel_render_keyboard() -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": "Cancel Render", "callback_data": "cancel_render"}]]}


def _format_elapsed(seconds: int | float | None) -> str:
    if seconds is None:
        return "0s"
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    return f"{mins}m {rem}s" if rem else f"{mins}m"


_REVISION_VERB_RE = re.compile(
    r"\b(?:shorter|longer|make|change|add|remove|fix|rewrite|edit|update|"
    r"ubah|ganti|tambah|hapus|pendek|pendekin|pendekkan|panjang|panjangin|revisi|singkat|perbaiki)\b",
    re.IGNORECASE,
)

_RENDER_STATUS_RE = re.compile(
    r"(?:\bdone\b|\bready\b|\bfinished\b|\bstatus\b|\bprogress\b|\beta\b|"
    r"\bhow\s+long\b|\bstill\s+(?:rendering|going|working)\b|\btaking\s+(?:so\s+)?long\b|"
    r"\bany\s+update\b|\budah\s+(?:selesai|jadi|kelar)\b|\bsudah\s+(?:selesai|jadi|kelar)\b|"
    r"\bselesai\s+belum\b|\bmasih\s+(?:lama|jalan|proses|render)\b|\bbelum\s+(?:jadi|selesai|kelar)\b|"
    r"\bkok\s+lama\b|\blama\s+banget\b|\bsampai\s+mana\b|\bsampe\s+mana\b)",
    re.IGNORECASE,
)


def _is_render_status_query(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 64:
        return False
    if _REVISION_VERB_RE.search(stripped):
        return False
    return bool(_RENDER_STATUS_RE.search(stripped))


_OAUTH_URL_RE = re.compile(r"https://\S+")
_LOGIN_TIMEOUT_SEC = 300.0

BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "model", "description": "Switch drafter model or backend"},
    {"command": "login", "description": "Sign in to Antigravity (Google AI Pro)"},
    {"command": "status", "description": "Check drafter, GPU, and active draft"},
    {"command": "new", "description": "Start a fresh draft (clears current)"},
    {"command": "cancel", "description": "Cancel pending login or clear draft"},
    {"command": "stopgpu", "description": "Stop the warm Colab T4 session"},
    {"command": "help", "description": "Show usage and supported file types"},
]


class HandwritingBot:
    def __init__(
        self,
        tg: TelegramClient,
        allowed_chat_id: str,
        gemini_api_key: str,
        data_dir: Path,
        state_dir: Path,
        colab_manager: ColabRenderManager,
        gemini_model: str | None = None,
        draft_backend: str = "gemini",
        agy_bin: str | None = None,
        agy_model: str | None = None,
    ):
        self.tg = tg
        self.allowed_chat_id = str(allowed_chat_id).strip()
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.draft_backend = (draft_backend or "gemini").strip().lower()
        self.agy_bin = agy_bin
        self.agy_model = (agy_model or DEFAULT_AGY_MODEL).strip()
        self.data_dir = Path(data_dir)
        self.state_dir = Path(state_dir)
        self.jobs_dir = self.state_dir / "jobs"
        self.draft_file = self.state_dir / "draft.json"
        self.conv_file = self.state_dir / "agy_conv.txt"
        self.config_file = self.state_dir / "config.json"
        self.offset_file = self.state_dir / "offset.txt"
        self.colab = colab_manager
        self.store = Store(self.data_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._draft_lock = threading.Lock()
        self._login_lock = threading.Lock()
        self._login_proc: subprocess.Popen[str] | None = None
        self._login_timer: threading.Timer | None = None
        self._login_deadline: float = 0.0
        self._render_thread: threading.Thread | None = None
        saved_cfg = self._load_config()
        if isinstance(saved_cfg.get("draft_backend"), str) and saved_cfg["draft_backend"].strip():
            self.draft_backend = saved_cfg["draft_backend"].strip().lower()
        if isinstance(saved_cfg.get("agy_model"), str) and saved_cfg["agy_model"].strip():
            self.agy_model = saved_cfg["agy_model"].strip()
        if isinstance(saved_cfg.get("gemini_model"), str) and saved_cfg["gemini_model"].strip():
            self.gemini_model = saved_cfg["gemini_model"].strip()

    def _is_allowed(self, chat_id: Any) -> bool:
        return str(chat_id).strip() == self.allowed_chat_id

    def _load_profile(self) -> dict[str, Any] | None:
        try:
            return select_profile(self.store, self.data_dir, None)
        except Exception:
            return None

    def _load_draft(self) -> dict[str, Any] | None:
        with self._draft_lock:
            if not self.draft_file.is_file():
                return None
            try:
                return json.loads(self.draft_file.read_text(encoding="utf-8"))
            except Exception:
                return None

    def _save_draft(self, spec: dict[str, Any]) -> None:
        with self._draft_lock:
            tmp = self.draft_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.draft_file)

    def _clear_draft(self) -> None:
        with self._draft_lock:
            self.draft_file.unlink(missing_ok=True)
            self.conv_file.unlink(missing_ok=True)

    def _load_conv_id(self) -> str | None:
        try:
            val = self.conv_file.read_text(encoding="utf-8").strip()
            return val or None
        except Exception:
            return None

    def _save_conv_id(self, conv_id: str | None) -> None:
        if not conv_id:
            self.conv_file.unlink(missing_ok=True)
            return
        tmp = self.conv_file.with_suffix(".tmp")
        tmp.write_text(str(conv_id).strip(), encoding="utf-8")
        os.replace(tmp, self.conv_file)

    def _clear_conv_id(self) -> None:
        self.conv_file.unlink(missing_ok=True)

    def _load_config(self) -> dict[str, Any]:
        if not self.config_file.is_file():
            return {}
        try:
            obj = json.loads(self.config_file.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _save_config(self) -> None:
        payload = {
            "draft_backend": self.draft_backend,
            "agy_model": self.agy_model,
            "gemini_model": self.gemini_model,
        }
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_file)

    def _apply_model_choice(self, backend: str, model: str | None) -> tuple[str, str]:
        self.draft_backend = backend
        if backend == "agy" and model:
            self.agy_model = model
        elif backend == "gemini" and model:
            self.gemini_model = model
        self._save_config()
        self._clear_conv_id()
        return self._active_drafter()

    def _format_model_confirmation(self, chat_id: str, chosen_backend: str, active_backend: str, active_model: str) -> None:
        if chosen_backend == "agy" and not is_agy_ready(self.agy_bin):
            self.tg.send_message(
                chat_id,
                f"Model set to agy ({self.agy_model}), but Antigravity CLI is not signed in yet. Tap below or send /login.",
                reply_markup=_login_keyboard(),
            )
            return
        note = f" (configured: {self.draft_backend})" if self.draft_backend == "auto" else ""
        self.tg.send_message(chat_id, f"Active drafter: {active_backend} ({active_model}){note}")

    def _has_pending_login(self) -> bool:
        with self._login_lock:
            if self._login_proc is None:
                return False
            if self._login_proc.poll() is not None or time.monotonic() >= self._login_deadline:
                return False
            return True

    def _abort_login_unlocked(self) -> bool:
        had = self._login_proc is not None
        if self._login_timer is not None:
            self._login_timer.cancel()
            self._login_timer = None
        proc = self._login_proc
        self._login_proc = None
        self._login_deadline = 0.0
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return had

    def _abort_login(self) -> bool:
        with self._login_lock:
            return self._abort_login_unlocked()

    def _start_agy_login(self, chat_id: str) -> None:
        agy_path = resolve_agy_bin(self.agy_bin)
        if not agy_path:
            self.tg.send_message(chat_id, "Antigravity CLI (agy) is not installed on this host.")
            return
        self._abort_login()
        try:
            proc = subprocess.Popen(
                [agy_path, "login", "--no-browser"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            self.tg.send_message(chat_id, f"Failed to start agy login: {exc}")
            return

        lines: list[str] = []
        found_url: list[str] = []
        url_event = threading.Event()

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.append(line)
                    m = _OAUTH_URL_RE.search(line)
                    if m and not found_url:
                        found_url.append(m.group(0).rstrip(".,);"))
                        url_event.set()
                        return
            finally:
                url_event.set()

        reader_t = threading.Thread(target=_reader, daemon=True)
        reader_t.start()
        url_event.wait(timeout=15.0)

        if found_url:
            with self._login_lock:
                self._login_proc = proc
                self._login_deadline = time.monotonic() + _LOGIN_TIMEOUT_SEC
                timer = threading.Timer(_LOGIN_TIMEOUT_SEC, self._abort_login)
                timer.daemon = True
                self._login_timer = timer
                timer.start()
            self.tg.send_message(
                chat_id,
                "Open this URL in your browser and sign in with your Google AI Pro account:\n\n"
                f"{found_url[0]}\n\n"
                "Then reply here with the authorization code (or full callback URL) within 5 minutes. Send /cancel to abort.",
            )
            return

        rc = proc.poll()
        if rc is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                pass
            rc = proc.poll()
        joined = "".join(lines).strip()
        if rc == 0 or "already signed in" in joined.lower():
            d_backend, d_model = self._active_drafter()
            self.tg.send_message(chat_id, f"Already signed in to Antigravity. Active drafter: {d_backend} ({d_model})")
            return
        msg_tail = joined[-300:] if joined else "no sign-in URL returned"
        self.tg.send_message(chat_id, f"Could not start Antigravity login: {msg_tail}")

    def _complete_agy_login(self, chat_id: str, code_input: str) -> None:
        with self._login_lock:
            proc = self._login_proc
            deadline = self._login_deadline
            timer = self._login_timer
            self._login_proc = None
            self._login_timer = None
            self._login_deadline = 0.0
        if timer is not None:
            timer.cancel()
        if proc is None or proc.poll() is not None or time.monotonic() >= deadline:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self.tg.send_message(chat_id, "Login session expired. Send /login to start a new sign-in.")
            return

        cleaned_code = code_input.strip()
        if not cleaned_code:
            self.tg.send_message(chat_id, "Empty code. Send /login to try again.")
            return
        try:
            assert proc.stdin is not None
            proc.stdin.write(cleaned_code + "\n")
            proc.stdin.flush()
            proc.stdin.close()
            out_rest = proc.stdout.read() if proc.stdout is not None else ""
            rc = proc.wait(timeout=30.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            self.tg.send_message(chat_id, "Antigravity login timed out or failed. Send /login to retry.")
            return

        if rc == 0 and is_agy_ready(self.agy_bin):
            d_backend, d_model = self._active_drafter()
            self.tg.send_message(chat_id, f"Signed in to Antigravity! Active drafter: {d_backend} ({d_model}).")
            return
        tail = (out_rest or "").strip().splitlines()
        detail = tail[-1][:180] if tail else f"exit code {rc}"
        self.tg.send_message(chat_id, f"Antigravity login failed ({detail}). Send /login to retry.")

    def _active_drafter(self) -> tuple[str, str]:
        return resolve_draft_backend(
            self.draft_backend,
            self.gemini_api_key,
            agy_bin=self.agy_bin,
            gemini_model=self.gemini_model,
            agy_model=self.agy_model,
        )

    def _load_offset(self) -> int:
        try:
            return int(self.offset_file.read_text(encoding="utf-8").strip())
        except Exception:
            return 0

    def _save_offset(self, offset: int) -> None:
        tmp = self.offset_file.with_suffix(".tmp")
        tmp.write_text(str(offset), encoding="utf-8")
        os.replace(tmp, self.offset_file)

    def _prune_jobs(self) -> None:
        dirs = sorted(
            (d for d in self.jobs_dir.iterdir() if d.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in dirs[MAX_SAVED_JOBS:]:
            shutil.rmtree(old, ignore_errors=True)

    def _send_draft_preview(self, chat_id: str, spec: dict[str, Any], note: str = "") -> None:
        preview = format_spec_preview(spec)
        if note:
            preview = f"{note}\n\n{preview}"
        self.tg.send_message(chat_id, preview, reply_markup=_draft_keyboard())

    def _safe_answer_callback(self, callback_id: str, text: str = "") -> None:
        try:
            self.tg.answer_callback(callback_id, text)
        except Exception as exc:
            print(f"[nh-bot] answerCallbackQuery warning: {exc}", file=sys.stderr, flush=True)

    def _handle_draft_error(self, chat_id: str, exc: Exception) -> None:
        if isinstance(exc, AgyAuthError):
            self.tg.send_message(chat_id, str(exc), reply_markup=_login_keyboard())
        elif isinstance(exc, RateLimitError):
            self.tg.send_message(chat_id, str(exc))
        elif isinstance(exc, (DraftError, ValueError)):
            self.tg.send_message(chat_id, f"Draft issue: {exc}")
        else:
            self.tg.send_message(chat_id, f"Unexpected error: {exc}")

    def _handle_message(self, msg: dict[str, Any]) -> None:
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if not self._is_allowed(chat_id):
            return

        text = (msg.get("text") or "").strip()
        caption = (msg.get("caption") or "").strip()

        # Commands
        if text in ("/start", "/help"):
            self.tg.send_message(
                chat_id,
                "NaturalHandwriting bot ready.\n"
                f"Send {SUPPORTED_DESC} or a prompt to draft in timmy-voice.\n"
                "Reply with text to revise the active draft before rendering.\n"
                "Commands: /status, /model, /login, /stopgpu, /new <prompt>, /cancel",
            )
            return

        if text == "/model" or text.startswith("/model "):
            arg = text[6:].strip()
            if not arg:
                d_backend, d_model = self._active_drafter()
                self.tg.send_message(
                    chat_id,
                    f"Active drafter: {d_backend} ({d_model})\n"
                    f"Mode: {self.draft_backend}\n"
                    "Tap a button or send: /model helium|neon|carbon|hydrogen|auto|gemini|<model-id>",
                    reply_markup=_model_keyboard(),
                )
                return
            try:
                chosen_b, chosen_m = parse_model_choice(arg)
            except ValueError as exc:
                self.tg.send_message(chat_id, str(exc), reply_markup=_model_keyboard())
                return
            active_b, active_m = self._apply_model_choice(chosen_b, chosen_m)
            self._format_model_confirmation(chat_id, chosen_b, active_b, active_m)
            return

        if text == "/login":
            self._start_agy_login(chat_id)
            return

        if text == "/status":
            st = self.colab.status()
            if st["rendering"]:
                elapsed = _format_elapsed(st.get("render_elapsed_sec"))
                gpu_state = f"rendering ({elapsed} elapsed)"
                markup = _cancel_render_keyboard()
            else:
                gpu_state = (
                    f"warm (auto-stop in ~{st['idle_remaining_min']}m)" if st["active"] else "stopped"
                )
                markup = None
            draft = self._load_draft()
            draft_state = f"{draft.get('title', 'active')} ({len(draft.get('blocks') or [])} blocks)" if draft else "none"
            d_backend, d_model = self._active_drafter()
            self.tg.send_message(
                chat_id,
                f"Drafter: {d_backend} ({d_model})\nGPU ({st['session_name']}): {gpu_state}\nActive draft: {draft_state}",
                reply_markup=markup,
            )
            return

        if text == "/stopgpu":
            stopped = self.colab.stop_session()
            self.tg.send_message(chat_id, "Colab T4 session stopped." if stopped else "Colab T4 session was already stopped.")
            return

        if text == "/cancel":
            if self._abort_login():
                self.tg.send_message(chat_id, "Antigravity login cancelled.")
                return
            if self.colab.status().get("rendering"):
                self.colab.cancel_render()
                self.tg.send_message(
                    chat_id,
                    "Render cancelled. Your draft is still saved. Tap Render to retry, or send /cancel again to clear the draft.",
                )
                return
            self._clear_draft()
            self.tg.send_message(chat_id, "Active draft cleared.")
            return

        # Route plain-text authorization code reply to pending /login session.
        if text and not text.startswith("/") and not msg.get("document") and not msg.get("photo"):
            if self._has_pending_login():
                self._complete_agy_login(chat_id, text)
                return

        # File or photo upload
        doc = msg.get("document")
        photos = msg.get("photo")
        if doc or photos:
            try:
                if doc:
                    file_id = doc["file_id"]
                    filename = doc.get("file_name") or "upload"
                    mime = doc.get("mime_type") or ""
                else:
                    largest = max(photos, key=lambda p: p.get("file_size", 0))
                    file_id = largest["file_id"]
                    filename = "photo.jpg"
                    mime = "image/jpeg"
                self.tg.send_message(chat_id, "Reading attachment and drafting in timmy-voice...")
                dl_name, blob = self.tg.download_file(file_id)
                use_name = filename if Path(filename).suffix else dl_name
                ing = ingest_bytes(use_name, blob, mime_type=mime)
                d_backend, d_model = self._active_drafter()
                meta: dict[str, Any] = {}
                self._clear_conv_id()
                spec = draft_spec(
                    self.gemini_api_key,
                    caption,
                    ingest=ing,
                    store=self.store,
                    profile=self._load_profile(),
                    model=d_model,
                    backend=d_backend,
                    agy_bin=self.agy_bin,
                    meta=meta,
                )
                self._save_draft(spec)
                self._save_conv_id(meta.get("conversation_id") if d_backend == "agy" else None)
                self._send_draft_preview(chat_id, spec, note=f"Ingested: {ing.summary}")
            except Exception as exc:
                self._handle_draft_error(chat_id, exc)
            return

        if not text:
            return

        # /new starts a fresh draft even if an old draft exists.
        force_new = False
        if text == "/new":
            self._clear_draft()
            self.tg.send_message(chat_id, "Draft cleared. Send a file or prompt for a new sheet.")
            return
        if text.startswith("/new "):
            force_new = True
            text = text[5:].strip()

        if not force_new:
            st = self.colab.status()
            if st.get("rendering") and _is_render_status_query(text):
                elapsed = _format_elapsed(st.get("render_elapsed_sec"))
                self.tg.send_message(
                    chat_id,
                    f"Still rendering on Colab T4 ({elapsed} elapsed). I'll send PNGs + PDF when ready.",
                    reply_markup=_cancel_render_keyboard(),
                )
                return

        active = None if force_new else self._load_draft()
        try:
            d_backend, d_model = self._active_drafter()
            meta: dict[str, Any] = {}
            if active is not None:
                self.tg.send_message(chat_id, "Revising draft...")
                spec = revise_spec(
                    self.gemini_api_key,
                    active,
                    text,
                    store=self.store,
                    profile=self._load_profile(),
                    model=d_model,
                    backend=d_backend,
                    agy_bin=self.agy_bin,
                    conversation_id=self._load_conv_id() if d_backend == "agy" else None,
                    meta=meta,
                )
            else:
                self._clear_conv_id()
                self.tg.send_message(chat_id, "Drafting in timmy-voice...")
                spec = draft_spec(
                    self.gemini_api_key,
                    text,
                    store=self.store,
                    profile=self._load_profile(),
                    model=d_model,
                    backend=d_backend,
                    agy_bin=self.agy_bin,
                    meta=meta,
                )
            self._save_draft(spec)
            self._save_conv_id(meta.get("conversation_id") if d_backend == "agy" else None)
            self._send_draft_preview(chat_id, spec)
        except Exception as exc:
            self._handle_draft_error(chat_id, exc)

    def _run_render_job(self, chat_id: str, spec: dict[str, Any], paper_theme: str) -> None:
        job_id = f"{int(time.time())}-{uuid.uuid4().hex[:6]}"
        out_dir = self.jobs_dir / job_id
        try:
            res = self.colab.render_spec(spec, out_dir=out_dir, paper_theme=paper_theme, fast=True)
            outputs = res.get("outputs") or {}
            pngs = [Path(p) for p in (outputs.get("png") or []) if Path(p).is_file()]
            pdf_raw = outputs.get("pdf")
            pdf_path = Path(pdf_raw) if pdf_raw and Path(pdf_raw).is_file() else None
            slate_raw = outputs.get("slate")
            has_slate = bool(slate_raw and Path(slate_raw).is_file())

            for idx, png in enumerate(pngs, start=1):
                cap = f"Page {idx}/{len(pngs)} ({paper_theme})" if len(pngs) > 1 else f"Preview ({paper_theme})"
                try:
                    self.tg.send_photo(chat_id, png, caption=cap)
                except Exception:
                    self.tg.send_document(chat_id, png, caption=cap)

            if pdf_path is not None:
                warnings = res.get("warnings") or []
                cap = f"{res.get('pages', len(pngs))} page(s), {res.get('strokes', 0)} strokes"
                if warnings:
                    cap += f", {len(warnings)} warning(s)"
                markup = _slate_keyboard(job_id) if has_slate else None
                self.tg.send_document(chat_id, pdf_path, caption=cap, reply_markup=markup)
            else:
                self.tg.send_message(chat_id, "Render finished, but no PDF output was produced.")
            self._prune_jobs()
        except ColabRenderCancelledError:
            return
        except ColabAuthError as exc:
            self.tg.send_message(chat_id, str(exc))
        except Exception as exc:
            self.tg.send_message(chat_id, f"Render failed: {exc}")

    def _handle_callback(self, cb: dict[str, Any]) -> None:
        cb_id = cb.get("id", "")
        msg = cb.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if not self._is_allowed(chat_id):
            return
        data = str(cb.get("data") or "")

        if data == "login:agy":
            self._safe_answer_callback(cb_id, "Starting Antigravity login...")
            self._start_agy_login(chat_id)
            return

        if data == "cancel_render":
            cancelled = self.colab.cancel_render()
            if cancelled:
                self._safe_answer_callback(cb_id, "Cancelling render...")
                self.tg.send_message(chat_id, "Render cancelled. Your draft is still saved. Tap Render to retry.")
            else:
                self._safe_answer_callback(cb_id, "No active render")
                self.tg.send_message(chat_id, "No render is currently running.")
            return

        if data.startswith("model:"):
            parts = data.split(":", 2)
            chosen_b = parts[1].strip().lower() if len(parts) > 1 else "auto"
            chosen_m = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
            if chosen_b not in ("auto", "agy", "gemini"):
                self._safe_answer_callback(cb_id, "Invalid model")
                return
            active_b, active_m = self._apply_model_choice(chosen_b, chosen_m)
            self._safe_answer_callback(cb_id, f"Switched to {active_b}")
            self._format_model_confirmation(chat_id, chosen_b, active_b, active_m)
            return

        if data == "cancel":
            if self._abort_login():
                self._safe_answer_callback(cb_id, "Login cancelled")
                self.tg.send_message(chat_id, "Antigravity login cancelled.")
                return
            self._clear_draft()
            self._safe_answer_callback(cb_id, "Draft cleared")
            self.tg.send_message(chat_id, "Draft cleared.")
            return

        if data.startswith("slate:"):
            job_id = Path(data.split(":", 1)[1]).name
            job_dir = self.jobs_dir / job_id
            candidates = list(job_dir.glob("*.slate-notebook")) if job_dir.is_dir() else []
            if not candidates:
                self._safe_answer_callback(cb_id, "File expired")
                self.tg.send_message(chat_id, "That .slate-notebook file was already pruned.")
                return
            self._safe_answer_callback(cb_id, "Sending .slate-notebook")
            self.tg.send_document(chat_id, candidates[0])
            return

        if data.startswith("revise:"):
            mode = data.split(":", 1)[1]
            if mode not in ("shorter", "longer"):
                self._safe_answer_callback(cb_id, "Unknown option")
                return
            active = self._load_draft()
            if active is None:
                self._safe_answer_callback(cb_id, "No active draft")
                self.tg.send_message(chat_id, "No active draft to revise. Send a file or prompt first.")
                return
            before_words = _count_words(active)
            if mode == "shorter":
                self._safe_answer_callback(cb_id, "Making it shorter...")
                self.tg.send_message(chat_id, "Making draft shorter...")
                target_words = max(60, round(before_words * 0.65))
                instruction = (
                    f"Shorten this draft noticeably from ~{before_words} words down to about {target_words} words. "
                    "Tighten phrasing across all text blocks while preserving any required top-line header, "
                    "key answers, formulas, and pseudocode."
                )
            else:
                self._safe_answer_callback(cb_id, "Adding detail...")
                self.tg.send_message(chat_id, "Adding more detail to draft...")
                target_words = max(before_words + 40, round(before_words * 1.35))
                instruction = (
                    f"Expand this draft from ~{before_words} words to about {target_words} words with clearer "
                    "step-by-step explanations across the text blocks. Keep concise handwriting length and "
                    "timmy-voice, and preserve any required top-line header, key answers, formulas, and pseudocode."
                )
            try:
                d_backend, d_model = self._active_drafter()
                meta: dict[str, Any] = {}
                spec = revise_spec(
                    self.gemini_api_key,
                    active,
                    instruction,
                    store=self.store,
                    profile=self._load_profile(),
                    model=d_model,
                    backend=d_backend,
                    agy_bin=self.agy_bin,
                    conversation_id=self._load_conv_id() if d_backend == "agy" else None,
                    meta=meta,
                )
                self._save_draft(spec)
                self._save_conv_id(meta.get("conversation_id") if d_backend == "agy" else None)
                after_words = _count_words(spec)
                verb = "Shortened" if mode == "shorter" else "Expanded"
                self._send_draft_preview(chat_id, spec, note=f"{verb} (~{before_words} -> ~{after_words} words)")
            except Exception as exc:
                self._handle_draft_error(chat_id, exc)
            return

        if data.startswith("render:"):
            theme = data.split(":", 1)[1]
            if theme not in ("yellow", "white"):
                theme = "yellow"
            active = self._load_draft()
            if active is None:
                self._safe_answer_callback(cb_id, "No active draft")
                self.tg.send_message(chat_id, "No active draft to render. Send a file or prompt first.")
                return
            st = self.colab.status()
            if st["rendering"]:
                elapsed = _format_elapsed(st.get("render_elapsed_sec"))
                self._safe_answer_callback(cb_id, "Already rendering")
                self.tg.send_message(
                    chat_id,
                    f"A render is already running on Colab T4 ({elapsed} elapsed). Wait for it to finish or cancel it.",
                    reply_markup=_cancel_render_keyboard(),
                )
                return
            self._safe_answer_callback(cb_id, f"Rendering ({theme})...")
            self.tg.send_message(
                chat_id,
                f"Rendering on Colab T4 ({theme} paper). I'll send PNGs + PDF when ready.",
                reply_markup=_cancel_render_keyboard(),
            )
            t = threading.Thread(target=self._run_render_job, args=(chat_id, active, theme), daemon=True)
            self._render_thread = t
            t.start()
            return

        self._safe_answer_callback(cb_id)

    def handle_update(self, update: dict[str, Any]) -> None:
        if update.get("callback_query"):
            self._handle_callback(update["callback_query"])
        elif update.get("message"):
            self._handle_message(update["message"])

    def run_forever(self) -> None:
        offset = self._load_offset()
        try:
            self.tg.set_my_commands(BOT_COMMANDS)
        except Exception as exc:
            print(f"[nh-bot] setMyCommands warning: {exc}", file=sys.stderr, flush=True)
        self.colab.start_idle_watcher()
        try:
            while True:
                try:
                    updates = self.tg.get_updates(offset, timeout=30)
                except urllib.error.HTTPError as exc:
                    print(f"[nh-bot] getUpdates HTTP {exc.code}", file=sys.stderr, flush=True)
                    time.sleep(5)
                    continue
                except Exception as exc:
                    print(f"[nh-bot] getUpdates error: {exc}", file=sys.stderr, flush=True)
                    time.sleep(5)
                    continue
                for u in updates:
                    offset = int(u["update_id"]) + 1
                    try:
                        self.handle_update(u)
                    except Exception as exc:
                        print(f"[nh-bot] update error: {exc}", file=sys.stderr, flush=True)
                    self._save_offset(offset)
        finally:
            self.colab.stop_idle_watcher()


def main() -> int:
    token = (os.environ.get("NH_TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("NH_TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    draft_backend = (os.environ.get("NH_DRAFT_BACKEND") or "auto").strip().lower()
    agy_bin = os.environ.get("NH_AGY_BIN", "").strip() or None
    agy_model = os.environ.get("NH_AGY_MODEL", "").strip() or DEFAULT_AGY_MODEL
    if not token or not chat_id:
        print("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.", file=sys.stderr)
        return 1
    if draft_backend == "gemini" and not gemini_key:
        print("Missing GEMINI_API_KEY. Set it in /etc/oci-homelab/nh-bot.env.", file=sys.stderr)
        return 1
    if draft_backend == "auto" and not gemini_key and not resolve_agy_bin(agy_bin):
        print("Missing both GEMINI_API_KEY and agy CLI binary.", file=sys.stderr)
        return 1

    repo_root = Path(__file__).resolve().parents[1]
    data_raw = (os.environ.get("NH_DATA_DIR") or os.environ.get("NATURAL_HANDWRITING_DATA") or "").strip()
    data_dir = Path(data_raw).expanduser().resolve() if data_raw else default_data_dir()
    state_raw = os.environ.get("NH_STATE_DIR", "").strip()
    state_dir = Path(state_raw).expanduser().resolve() if state_raw else (data_dir / "bot_state")
    session_name = os.environ.get("NH_COLAB_SESSION", "nh-oci").strip() or "nh-oci"
    idle_min = int(os.environ.get("NH_IDLE_STOP_MINUTES", "30"))
    gemini_model = os.environ.get("NH_GEMINI_MODEL", "").strip() or None

    tg = TelegramClient(token)

    def _notify_idle(sess: str) -> None:
        try:
            tg.send_message(chat_id, f"Stopped idle Colab T4 session ({sess}).")
        except Exception:
            pass

    colab = ColabRenderManager(
        repo_root=repo_root,
        python_bin=sys.executable,
        data_dir=data_dir,
        session_name=session_name,
        gpu="T4",
        idle_minutes=idle_min,
        colab_timeout=int(os.environ.get("NH_COLAB_TIMEOUT", "600")),
        on_idle_stop=_notify_idle,
    )
    bot = HandwritingBot(
        tg=tg,
        allowed_chat_id=chat_id,
        gemini_api_key=gemini_key,
        data_dir=data_dir,
        state_dir=state_dir,
        colab_manager=colab,
        gemini_model=gemini_model,
        draft_backend=draft_backend,
        agy_bin=agy_bin,
        agy_model=agy_model,
    )
    active_b, active_m = bot._active_drafter()
    print(
        f"[nh-bot] started (drafter={active_b}:{active_m}, session={session_name}, idle_stop={idle_min}m, data={data_dir})",
        flush=True,
    )
    bot.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
