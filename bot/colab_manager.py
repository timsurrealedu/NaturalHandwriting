"""Serialized warm Colab T4 session manager with dead-session retry and idle auto-stop."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable


class ColabAuthError(RuntimeError):
    pass


class ColabRenderCancelledError(RuntimeError):
    pass


_AUTH_MARKERS = (
    "invalid_grant",
    "re-authenticate",
    "authorization code",
    "keyring",
    "no credentials",
    "unauthenticated",
    "login required",
    "could not read the oauth token",
    "401 unauthorized",
)

_DEAD_SESSION_MARKERS = (
    "not found",
    "no such session",
    "session does not exist",
    "terminated",
    "disconnected",
    "not running",
    "expired",
    "timed out",
    "timeout",
    "wedged",
)


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2.0)
                return
            except Exception:
                pass
        except ProcessLookupError:
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _is_auth_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _AUTH_MARKERS)


def _is_dead_session_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _DEAD_SESSION_MARKERS)


def _parse_renderer_json(raw_stdout: str) -> dict[str, Any]:
    """Parse JSON from render_handwriting.py --json even if noisy logs preceded it."""
    text = (raw_stdout or "").strip()
    if not text:
        raise RuntimeError("Renderer returned empty stdout.")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    # Scan backwards for the last valid top-level JSON object (preferring one with 'outputs').
    fallback_obj: dict[str, Any] | None = None
    pos = len(text)
    while True:
        idx = text.rfind("{", 0, pos)
        if idx == -1:
            break
        try:
            candidate, end = decoder.raw_decode(text, idx)
            if isinstance(candidate, dict) and not text[end:].strip():
                if "outputs" in candidate:
                    return candidate
                if fallback_obj is None:
                    fallback_obj = candidate
        except json.JSONDecodeError:
            pass
        pos = idx
    if fallback_obj is not None:
        return fallback_obj
    raise RuntimeError(f"Renderer returned invalid JSON: {text[:300]}")


class ColabRenderManager:
    def __init__(
        self,
        repo_root: Path,
        python_bin: str,
        data_dir: Path,
        session_name: str = "nh-oci",
        gpu: str = "T4",
        idle_minutes: int = 30,
        colab_timeout: int = 600,
        on_idle_stop: Callable[[str], None] | None = None,
    ):
        self.repo_root = Path(repo_root)
        self.python_bin = str(python_bin)
        self.data_dir = Path(data_dir)
        self.session_name = session_name
        self.gpu = gpu
        self.idle_minutes = max(1, int(idle_minutes))
        self.colab_timeout = int(colab_timeout)
        self.on_idle_stop = on_idle_stop

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._session_active = False
        self._rendering = False
        self._render_started_at = 0.0
        self._cancel_requested = False
        self._active_proc: subprocess.Popen[str] | None = None
        self._last_used = 0.0
        self._stop_event = threading.Event()
        self._watcher: threading.Thread | None = None

    def _colab_bin(self) -> str:
        found = shutil.which("colab")
        if found:
            return found
        sibling = Path(self.python_bin).parent / "colab"
        if sibling.is_file():
            return str(sibling)
        raise RuntimeError("colab CLI not found in PATH or bot venv.")

    def _run(self, cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        bin_dir = str(Path(self.python_bin).parent)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        with self._state_lock:
            track_proc = self._rendering
            if track_proc and self._cancel_requested:
                raise ColabRenderCancelledError("Render cancelled.")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name == "posix"),
        )
        if track_proc:
            with self._state_lock:
                if self._cancel_requested:
                    _terminate_proc(proc)
                    raise ColabRenderCancelledError("Render cancelled.")
                self._active_proc = proc
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5.0)
            except Exception:
                stdout, stderr = "", ""
            if track_proc:
                with self._state_lock:
                    if self._cancel_requested:
                        raise ColabRenderCancelledError("Render cancelled.")
            err_msg = ((stderr or "").strip() + f"\nCommand timed out after {timeout}s (disconnected)").strip()
            return subprocess.CompletedProcess(cmd, 124, stdout=stdout or "", stderr=err_msg)
        finally:
            if track_proc:
                with self._state_lock:
                    if self._active_proc is proc:
                        self._active_proc = None
        if track_proc:
            with self._state_lock:
                if self._cancel_requested:
                    raise ColabRenderCancelledError("Render cancelled.")
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout=stdout or "", stderr=stderr or "")

    def cancel_render(self) -> bool:
        """Cancel an in-flight render without waiting on the session lock."""
        with self._state_lock:
            if not self._rendering:
                return False
            self._cancel_requested = True
            proc = self._active_proc
        if proc is not None:
            _terminate_proc(proc)
        return True

    def _create_session(self) -> None:
        colab = self._colab_bin()
        cmd = [colab, "new", "-s", self.session_name]
        if self.gpu and self.gpu.lower() != "none":
            cmd.extend(["--gpu", self.gpu])
        proc = self._run(cmd, timeout=180)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            if _is_auth_error(combined):
                raise ColabAuthError("Colab auth expired or missing. SSH into OCI and re-authenticate colab-cli.")
            raise RuntimeError(f"Failed to start Colab session {self.session_name}: {combined.strip()[:400]}")
        with self._state_lock:
            self._session_active = True
            self._last_used = time.monotonic()

    def ensure_session(self) -> None:
        with self._state_lock:
            active = self._session_active
        if active:
            return
        colab = self._colab_bin()
        listed = self._run([colab, "sessions"], timeout=60)
        list_out = (listed.stdout or "") + "\n" + (listed.stderr or "")
        if _is_auth_error(list_out):
            raise ColabAuthError("Colab auth expired or missing. SSH into OCI and re-authenticate colab-cli.")
        if listed.returncode == 0 and self.session_name in (listed.stdout or ""):
            with self._state_lock:
                self._session_active = True
                self._last_used = time.monotonic()
            return
        self._create_session()

    def stop_session(self) -> bool:
        self.cancel_render()
        with self._lock:
            return self._stop_session_unlocked()

    def _stop_session_unlocked(self) -> bool:
        colab = self._colab_bin()
        proc = self._run([colab, "stop", "-s", self.session_name], timeout=60)
        with self._state_lock:
            was_active = self._session_active
            self._session_active = False
        return proc.returncode == 0 or was_active

    def _invoke_cli(self, spec_path: Path, out_dir: Path, paper_theme: str, fast: bool) -> subprocess.CompletedProcess[str]:
        cmd = [
            self.python_bin,
            str(self.repo_root / "scripts" / "render_handwriting.py"),
            "--data-dir", str(self.data_dir),
            "--spec", str(spec_path),
            "--backend", "colab",
            "--no-local-fallback",
            "--colab-gpu", self.gpu,
            "--colab-session", self.session_name,
            "--colab-timeout", str(self.colab_timeout),
            "--paper-theme", paper_theme,
            "--formats", "png,pdf,slate",
            "--out-dir", str(out_dir),
            "--json",
        ]
        if fast:
            cmd.append("--fast")
        return self._run(cmd, timeout=self.colab_timeout + 300)

    def render_spec(
        self,
        spec: dict[str, Any],
        out_dir: Path,
        paper_theme: str = "yellow",
        fast: bool = True,
    ) -> dict[str, Any]:
        """Render spec on the warm Colab T4 session, retrying once if the session expired."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        spec_path = out_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

        with self._lock:
            with self._state_lock:
                self._rendering = True
                self._render_started_at = time.monotonic()
                self._cancel_requested = False
            try:
                self.ensure_session()
                proc = self._invoke_cli(spec_path, out_dir, paper_theme, fast)
                if proc.returncode != 0:
                    with self._state_lock:
                        if self._cancel_requested:
                            raise ColabRenderCancelledError("Render cancelled.")
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    if _is_auth_error(combined):
                        raise ColabAuthError("Colab auth expired or missing. SSH into OCI and re-authenticate colab-cli.")
                    if _is_dead_session_error(combined):
                        self._stop_session_unlocked()
                        self._create_session()
                        proc = self._invoke_cli(spec_path, out_dir, paper_theme, fast)
                        with self._state_lock:
                            if self._cancel_requested:
                                raise ColabRenderCancelledError("Render cancelled.")
                        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                        if proc.returncode != 0:
                            if _is_auth_error(combined):
                                raise ColabAuthError("Colab auth expired or missing. SSH into OCI and re-authenticate colab-cli.")
                            raise RuntimeError(f"Render failed after session restart: {combined.strip()[-600:]}")
                    else:
                        raise RuntimeError(f"Render failed: {combined.strip()[-600:]}")

                with self._state_lock:
                    self._session_active = True
                    self._last_used = time.monotonic()

                return _parse_renderer_json(proc.stdout or "")
            except ColabRenderCancelledError:
                raise
            finally:
                with self._state_lock:
                    self._rendering = False
                    self._render_started_at = 0.0
                    self._cancel_requested = False
                    self._active_proc = None

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            active = self._session_active
            rendering = self._rendering
            last_used = self._last_used
            render_started_at = self._render_started_at
        idle_rem = None
        if active and not rendering and last_used > 0:
            elapsed = time.monotonic() - last_used
            idle_rem = max(0, int(round((self.idle_minutes * 60 - elapsed) / 60)))
        render_elapsed_sec = None
        if rendering and render_started_at > 0:
            render_elapsed_sec = max(0, int(round(time.monotonic() - render_started_at)))
        return {
            "session_name": self.session_name,
            "active": active,
            "rendering": rendering,
            "idle_remaining_min": idle_rem,
            "render_elapsed_sec": render_elapsed_sec,
        }

    def start_idle_watcher(self) -> None:
        if self._watcher is not None and self._watcher.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(60.0):
                with self._state_lock:
                    should_stop = (
                        self._session_active
                        and not self._rendering
                        and self._last_used > 0
                        and (time.monotonic() - self._last_used) >= self.idle_minutes * 60
                    )
                if should_stop:
                    try:
                        self.stop_session()
                        if self.on_idle_stop:
                            self.on_idle_stop(self.session_name)
                    except Exception:
                        pass

        self._watcher = threading.Thread(target=_loop, name="colab-idle-watcher", daemon=True)
        self._watcher.start()

    def stop_idle_watcher(self) -> None:
        self._stop_event.set()
        if self._watcher is not None:
            self._watcher.join(timeout=2.0)
