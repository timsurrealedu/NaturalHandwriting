"""Gemini Free Tier PageSpec drafter with baked-in timmy-voice rules and deterministic sanitizer."""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.error
import urllib.request

from backend.generation import validate_spec_for_render
from backend.schema import InvalidInput, page_spec
from .ingest import IngestResult

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_AGY_MODEL = "gemini-helium-high"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

MODEL_ALIASES: dict[str, str] = {
    "helium": "gemini-helium-high",
    "helium-med": "gemini-helium-medium",
    "helium-low": "gemini-helium-low",
    "neon": "gemini-4-neon-high",
    "neon-med": "gemini-4-neon-medium",
    "carbon": "gemini-4-carbon-high",
    "hydrogen": "gemini-4-hydrogen-high",
}

_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "application/pdf": ".pdf",
}

_AGY_AUTH_MARKERS = (
    "authentication required",
    "not signed in",
    "please sign in",
    "login required",
    "unauthenticated",
    "invalid_grant",
    "agy login",
)

_AGY_RATE_MARKERS = (
    "rate limit",
    "quota",
    "429",
    "limit reached",
    "too many requests",
)

SYSTEM_PROMPT = """You draft handwritten assignment answer sheets as NaturalHandwriting PageSpec JSON.
Write strictly in Timmy's personal voice (timmy-voice) so the sheet reads like a real university student, never an AI.

TIMMY'S 7 VOICE LAWS (MANDATORY):
1. Direct opening, zero throat-clearing. Start sentence 1 straight on the answer, definition, or stance. Never write warm-ups like "Di era modern...", "Tak dapat dipungkiri...", "Dalam lanskap...", "Let's dive in", or "Here's what you need to know".
2. Continuous flowing prose blocks. Prefer cohesive paragraphs over bulleted bold-label lists unless the prompt asks for a table, tree, or pseudocode.
3. Strict punctuation fingerprint: ZERO em-dashes, ZERO en-dashes, ZERO semicolons, ZERO markdown bold (**), ZERO inline backticks. Use commas for appositives and pivots.
4. Bursty sentence lengths. Mix short 9-16 word anchor sentences with longer comma-chained reasoning sentences.
5. Plain grounded vocabulary. In Indonesian use adalah, artinya, bisa, dibanding, ketimbang, masuk akal, jalur tengah. Cut AI buzzwords like krusial, vital, menyoroti, menggarisbawahi, lanskap, secara holistik/komprehensif, "bukan sekadar X melainkan Y". In English use plain verbs (is, means, can) and avoid delve, tapestry, crucial, underscore, seamless.
6. Concrete examples and pragmatic middle ground. Ground abstractions in short real examples.
7. Concrete, quiet endings. Stop on the last concrete step or result. Never add "Kesimpulannya...", "Pada akhirnya...", or "Overall...".

ASSIGNMENT REGISTER (MANDATORY, SEMI-FORMAL):
- Always write assignments and answer sheets in clean semi-formal Indonesian/English university register (timmy-voice Academic/Assignment mode). Keep it direct and natural, never chatty or slangy.
- NEVER use overly informal Indonesian slang: cuma, doang, aja, gak, nggak, ga, udah, banget, kayak, kaya (meaning seperti), gimana, kalo, pake, emang, bikin, biar, sih, kok, nih, tuh, dong, deh, gitu, tapi.
- Use clean standard equivalents instead: hanya, saja, tidak, sudah, sangat, seperti, bagaimana, jika, menggunakan, memang, membuat, agar, namun.

HANDWRITTEN LENGTH BUDGET:
- Keep Indonesian prose concise: about 120-160 words per sheet (short, crisp student answers suited for lined A4 paper).
- Show clean math steps without filler commentary.
- Match the language of the user prompt / assignment (default Indonesian when prompt is Indonesian, English when English).

ASSIGNMENT TOP-LINE HEADER (MANDATORY):
- Whenever the user asks to generate an assignment (tugas, homework, latihan, soal, exercise, quiz, answer sheet, or uploaded assignment slides/PDF) and does NOT explicitly request a non-assignment note or a different header, put "2902578396 Timothy Sebastian Darmawan" on the very first top line of the page inside blocks[0] (for example {"kind": "text", "text": "2902578396 Timothy Sebastian Darmawan"} or "2902578396 Timothy Sebastian Darmawan\\nSesi 15").
- Top-level "title" is metadata only and is NOT rendered onto the page, so never put the student ID/name header only in "title".

PAGESPEC JSON SCHEMA (return JSON ONLY, no markdown fences):
{
  "title": "Short Sheet Title",
  "layout": "auto",
  "blocks": [
    { "kind": "heading", "text": "1. Topic Title" },
    { "kind": "text", "text": "Crisp paragraph with inline $x^2 + 1$ math if needed." },
    { "kind": "math", "latex": "\\\\frac{1}{n}\\\\sum_{i=1}^{n} x_i" },
    { "kind": "plot", "expression": "sin(x)", "xmin": -6.28, "xmax": 6.28, "labels": true },
    { "kind": "table", "headers": ["A", "B"], "rows": [["1", "2"]] },
    { "kind": "tree", "root": { "label": "Root", "children": [{ "label": "Child" }] } },
    { "kind": "diagram", "elements": [
      { "shape": "rounded", "x": 0, "y": 0, "width": 120, "height": 48, "label": "Input" },
      { "shape": "arrow", "x": 120, "y": 24, "width": 60, "height": 0, "label": "" },
      { "shape": "rounded", "x": 180, "y": 0, "width": 120, "height": 48, "label": "Output" }
    ]}
  ]
}

STRICT GROUNDING (ANTI-HALLUCINATION, MANDATORY):
- Answer ONLY the exact exercise, question(s), or topic actually present in the attached slides/document or user prompt.
- NEVER invent, substitute, or hallucinate a generic textbook exercise (such as Climbing Stairs or Fibonacci) if the attachment asks a different question.
- Preserve the exact problem numbers, variable names, arrays, constraints, and inputs given in the source slides or images.
- If the user asks to solve an exercise from an attached file and NO exercise question is visible in the extracted text or attached images, do NOT make up a problem: output a single text block stating which slide numbers were read and asking the user to send a screenshot or PDF of the exercise slide.

RENDERER SAFETY RULES (MANDATORY):
- NEVER use underscores "_" outside $...$ math (use camelCase like currMax, maxP, minP instead of curr_max).
- Wrap operators like <=, >=, !=, ->, == inside inline $...$ LaTeX when writing math, or use plain words ("kurang dari sama dengan", "to") in prose.
- Avoid placing a period immediately after closing inline math (write "$O(1)$ saja." or end on a word instead of "$O(1)$.").
- Do NOT insert manual mid-sentence newlines in prose paragraphs; the renderer wraps full lines automatically.
- Keep diagram coordinates compact starting near (0, 0) (around 260-340 px wide).
- For pseudocode blocks, set "layout": {"breakBefore": true} so blocks stay intact on one page.
- For pseudocode blocks, indent loop and conditional bodies with 4 spaces (for numbered CLRS lines put 4 extra spaces after the line number, e.g. "5     res[i] = val[i]"; for unnumbered lines use "    res[i] = ..."). Keep single-line "if n = 1 return 1" unindented.
- Allowed layout modes: "auto" or "compact". Do not emit paper colors unless the user explicitly asked.
"""


class DraftError(RuntimeError):
    pass


class RateLimitError(DraftError):
    pass


class AgyAuthError(DraftError):
    pass


def resolve_agy_bin(explicit: str | None = None) -> str | None:
    """Locate the Antigravity CLI (agy) binary."""
    cand = (explicit or os.environ.get("NH_AGY_BIN") or "").strip()
    if cand:
        p = Path(cand).expanduser()
        return str(p) if p.is_file() else shutil.which(cand)
    found = shutil.which("agy")
    if found:
        return found
    home_bin = Path.home() / ".local" / "bin" / "agy"
    if home_bin.is_file():
        return str(home_bin)
    return None


def is_agy_ready(agy_bin: str | None = None) -> bool:
    """Return True iff agy is installed and currently signed in."""
    path = resolve_agy_bin(agy_bin)
    if not path:
        return False
    try:
        proc = subprocess.run(
            [path, "login", "--status"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def resolve_draft_backend(
    backend: str | None,
    api_key: str,
    agy_bin: str | None = None,
    *,
    gemini_model: str | None = None,
    agy_model: str | None = None,
) -> tuple[str, str]:
    """Resolve (backend, model) from 'auto'|'agy'|'gemini'."""
    mode = (backend or os.environ.get("NH_DRAFT_BACKEND") or "gemini").strip().lower()
    g_model = (gemini_model or os.environ.get("NH_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    a_model = (agy_model or os.environ.get("NH_AGY_MODEL") or DEFAULT_AGY_MODEL).strip()
    if mode == "agy":
        return "agy", a_model
    if mode == "gemini":
        return "gemini", g_model
    if mode == "auto":
        if is_agy_ready(agy_bin):
            return "agy", a_model
        if (api_key or "").strip():
            return "gemini", g_model
        return "agy", a_model
    raise DraftError(f"Unsupported NH_DRAFT_BACKEND: {mode!r} (use auto, agy, or gemini).")


def parse_model_choice(raw: str) -> tuple[str, str | None]:
    """Parse '/model <choice>' into (backend, model_id_or_none)."""
    val = (raw or "").strip()
    if not val:
        raise ValueError("Provide a model name or alias (e.g. helium, neon, carbon, auto, gemini).")
    low = val.lower()
    if low == "auto":
        return "auto", None
    if low == "gemini":
        return "gemini", None
    if low == "agy":
        return "agy", None
    if ":" in val:
        prefix, rest = val.split(":", 1)
        p_low = prefix.strip().lower()
        rest_s = rest.strip()
        if p_low == "gemini":
            return "gemini", (rest_s or None)
        if p_low == "agy":
            return "agy", (MODEL_ALIASES.get(rest_s.lower(), rest_s) if rest_s else None)
        if p_low == "auto":
            return "auto", None
        raise ValueError(f"Unknown backend prefix: {prefix!r} (use agy, gemini, or auto).")
    return "agy", MODEL_ALIASES.get(low, val)


def _snake_to_camel(match: re.Match[str]) -> str:
    parts = [p for p in match.group(0).split("_") if p]
    if not parts:
        return ""
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


_SLANG_REPLACEMENTS = {
    "cuma": "hanya",
    "doang": "saja",
    "aja": "saja",
    "nggak": "tidak",
    "ngga": "tidak",
    "gak": "tidak",
    "udah": "sudah",
    "banget": "sangat",
    "gimana": "bagaimana",
    "kalo": "jika",
    "pake": "memakai",
    "emang": "memang",
    "bikin": "membuat",
}
_SLANG_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _SLANG_REPLACEMENTS) + r")\b",
    flags=re.IGNORECASE,
)


def _replace_slang(match: re.Match[str]) -> str:
    word = match.group(0)
    repl = _SLANG_REPLACEMENTS[word.lower()]
    if word.isupper():
        return repl.upper()
    if word[0].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _sanitize_prose_segment(seg: str) -> str:
    s = seg.replace("\u00a0", " ")
    s = s.replace("\u2014", ", ").replace("\u2013", ", ")
    s = s.replace(";", ", ")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u2026", "...")
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = s.replace("`", "")
    # Replace unambiguous informal Indonesian slang while keeping casing intact.
    s = _SLANG_RE.sub(_replace_slang, s)
    # Convert snake_case identifiers to camelCase and remove stray '_' pad tokens.
    s = re.sub(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b", _snake_to_camel, s)
    s = s.replace("_", "")
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,+", ", ", s)
    cleaned_lines = []
    for ln in s.replace("\t", "    ").split("\n"):
        m_num = re.match(r"^(\s*\d+[.)]?)( {2,})(.*)$", ln)
        if m_num:
            prefix, rest = m_num.group(1) + m_num.group(2), m_num.group(3)
            cleaned_lines.append(prefix + re.sub(r" {2,}", " ", rest))
        else:
            m_lead = re.match(r"^( +)(.*)$", ln)
            if m_lead:
                prefix, rest = m_lead.group(1), m_lead.group(2)
                cleaned_lines.append(prefix + re.sub(r" {2,}", " ", rest))
            else:
                cleaned_lines.append(re.sub(r" {2,}", " ", ln))
    return "\n".join(cleaned_lines)


def sanitize_prose_text(text: str) -> str:
    """Apply deterministic anti-AI punctuation and '_' cleanup outside $...$ math."""
    if not isinstance(text, str) or not text:
        return text
    parts = re.split(r"(\$[^$\n]+?\$)", text)
    out = []
    for part in parts:
        if len(part) >= 3 and part.startswith("$") and part.endswith("$"):
            out.append(part)
        else:
            out.append(_sanitize_prose_segment(part))
    return "".join(out)


def sanitize_spec_prose(raw_spec: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of raw_spec with prose fields sanitized while leaving LaTeX untouched."""
    spec = copy.deepcopy(raw_spec)
    if isinstance(spec.get("title"), str):
        spec["title"] = sanitize_prose_text(spec["title"]).strip() or "Handwriting Note"

    for blk in spec.get("blocks") or []:
        if not isinstance(blk, dict):
            continue
        kind = blk.get("kind")
        if kind in ("text", "heading") and isinstance(blk.get("text"), str):
            sanitized = sanitize_prose_text(blk["text"])
            if kind == "text" and "\n" in sanitized:
                blk["text"] = "\n".join(ln.rstrip() for ln in sanitized.split("\n")).strip("\n")
            else:
                blk["text"] = sanitized.strip()
        elif kind == "table":
            for key in ("headers", "footer"):
                if isinstance(blk.get(key), list):
                    blk[key] = [sanitize_prose_text(str(c)).strip() for c in blk[key]]
            if isinstance(blk.get("rows"), list):
                blk["rows"] = [
                    [sanitize_prose_text(str(c)).strip() for c in row] if isinstance(row, list) else row
                    for row in blk["rows"]
                ]
        elif kind == "tree" and isinstance(blk.get("root"), dict):
            def _clean_node(node: dict[str, Any]) -> None:
                if isinstance(node.get("label"), str):
                    node["label"] = sanitize_prose_text(node["label"]).strip()
                for ch in node.get("children") or []:
                    if isinstance(ch, dict):
                        _clean_node(ch)
            _clean_node(blk["root"])
        elif kind == "diagram" and isinstance(blk.get("elements"), list):
            for el in blk["elements"]:
                if isinstance(el, dict) and isinstance(el.get("label"), str) and el["label"]:
                    el["label"] = sanitize_prose_text(el["label"]).strip()
        elif kind == "plot":
            for fk in ("xLabel", "yLabel"):
                if isinstance(blk.get(fk), str) and blk[fk]:
                    blk[fk] = sanitize_prose_text(blk[fk]).strip()
            for lk in ("points", "vlines", "hlines", "expressions"):
                if isinstance(blk.get(lk), list):
                    for entry in blk[lk]:
                        if isinstance(entry, dict) and isinstance(entry.get("label"), str) and entry["label"]:
                            entry["label"] = sanitize_prose_text(entry["label"]).strip()
    return spec


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise DraftError("Model returned JSON that is not a PageSpec object.")
    return obj


def _call_gemini(
    api_key: str,
    parts: list[dict[str, Any]],
    model: str | None = None,
    timeout: int = 90,
) -> str:
    if not api_key:
        raise DraftError("GEMINI_API_KEY is not configured.")
    chosen_model = (model or os.environ.get("NH_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    url = f"{GEMINI_API_BASE}/{chosen_model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.4,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code == 429:
            raise RateLimitError("Gemini free-tier rate limit reached (429). Wait a minute and retry.") from exc
        raise DraftError(f"Gemini API error ({exc.code}): {detail}") from exc
    except Exception as exc:
        raise DraftError(f"Gemini request failed: {exc}") from exc

    candidates = body.get("candidates") or []
    if not candidates:
        raise DraftError("Gemini returned no candidates.")
    cand_parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in cand_parts if isinstance(p, dict)).strip()
    if not text:
        raise DraftError("Gemini returned an empty response.")
    return text


def _parse_agy_envelope(raw_stdout: str) -> dict[str, Any]:
    """Parse JSON envelope from agy --output-format json even if warnings preceded it."""
    text = (raw_stdout or "").strip()
    if not text:
        raise DraftError("Antigravity CLI returned empty stdout.")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    fallback_obj: dict[str, Any] | None = None
    pos = len(text)
    while True:
        idx = text.rfind("{", 0, pos)
        if idx == -1:
            break
        try:
            candidate, end = decoder.raw_decode(text, idx)
            if isinstance(candidate, dict) and not text[end:].strip():
                if "response" in candidate or "status" in candidate:
                    return candidate
                if fallback_obj is None:
                    fallback_obj = candidate
        except json.JSONDecodeError:
            pass
        pos = idx
    if fallback_obj is not None:
        return fallback_obj
    raise DraftError(f"Antigravity CLI returned invalid JSON envelope: {text[:300]}")


def _call_agy(
    prompt_text: str,
    *,
    attachments: list[tuple[str, bytes]] | None = None,
    attachment_labels: list[str] | None = None,
    model: str | None = None,
    agy_bin: str | None = None,
    conversation_id: str | None = None,
    timeout: int = 180,
) -> tuple[str, str | None]:
    """Invoke Antigravity CLI (agy -p) and return (response_text, conversation_id)."""
    agy_path = resolve_agy_bin(agy_bin)
    if not agy_path:
        raise DraftError("Antigravity CLI (agy) is not installed on this host.")
    chosen_model = (model or os.environ.get("NH_AGY_MODEL") or DEFAULT_AGY_MODEL).strip()

    with tempfile.TemporaryDirectory(prefix="nh_agy_") as tmp_dir:
        prompt_parts: list[str] = []
        if attachments:
            labels = attachment_labels or []
            file_lines: list[str] = []
            for idx, (mime, blob) in enumerate(attachments, start=1):
                ext = _MIME_EXT.get((mime or "").strip().lower(), ".bin")
                dest = Path(tmp_dir) / f"attachment_{idx:02d}{ext}"
                dest.write_bytes(blob)
                lbl = labels[idx - 1] if (idx - 1) < len(labels) and labels[idx - 1] else f"Attachment {idx}"
                file_lines.append(f"- {lbl}: {dest}")
            prompt_parts.append(
                "Before producing the PageSpec JSON, inspect every attached file below using read_file:\n"
                + "\n".join(file_lines)
            )
        prompt_parts.append(prompt_text)
        full_prompt = "\n\n".join(prompt_parts)

        cmd = [
            agy_path,
            "-p",
            full_prompt,
            "--model",
            chosen_model,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout}s",
        ]
        if conversation_id:
            cmd.extend(["--conversation", conversation_id])

        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout + 30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DraftError(f"Antigravity CLI timed out after {timeout}s.") from exc
        except Exception as exc:
            raise DraftError(f"Antigravity CLI failed to launch: {exc}") from exc

    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
    low = combined.lower()
    if proc.returncode != 0:
        if any(m in low for m in _AGY_AUTH_MARKERS):
            raise AgyAuthError("Antigravity CLI is not signed in. Send /login in Telegram (or run ~/.local/bin/agy login --no-browser on OCI).")
        if any(m in low for m in _AGY_RATE_MARKERS):
            raise RateLimitError("Antigravity CLI quota/rate limit reached. Wait and retry.")
        raise DraftError(f"Antigravity CLI error ({proc.returncode}): {combined[-400:]}")

    env = _parse_agy_envelope(proc.stdout or "")
    status = str(env.get("status") or "").upper()
    resp_text = str(env.get("response") or "").strip()
    if status and status != "SUCCESS" and not resp_text:
        if any(m in low for m in _AGY_AUTH_MARKERS):
            raise AgyAuthError("Antigravity CLI is not signed in. Send /login in Telegram (or run ~/.local/bin/agy login --no-browser on OCI).")
        if any(m in low for m in _AGY_RATE_MARKERS):
            raise RateLimitError("Antigravity CLI quota/rate limit reached. Wait and retry.")
        raise DraftError(f"Antigravity CLI returned status {status}: {str(env)[:300]}")
    if not resp_text:
        raise DraftError("Antigravity CLI returned an empty response.")
    conv_id = str(env.get("conversation_id") or "").strip() or conversation_id
    return resp_text, conv_id


def _validate_or_repair(
    api_key: str,
    raw_obj: dict[str, Any],
    store: Any = None,
    profile: dict[str, Any] | None = None,
    model: str | None = None,
    *,
    backend: str = "gemini",
    agy_bin: str | None = None,
    conversation_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _check(candidate: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        sanitized = sanitize_spec_prose(candidate)
        try:
            spec = page_spec(sanitized)
        except InvalidInput as exc:
            return None, [str(exc)]
        errs = validate_spec_for_render(spec, store=store, profile=profile)
        return spec, errs

    spec, errs = _check(raw_obj)
    if spec is not None and not errs:
        return spec

    repair_prompt = (
        "Fix the validation errors in this PageSpec JSON and return ONLY the repaired JSON object.\n"
        f"Errors:\n- " + "\n- ".join(errs) + "\n\n"
        f"Current JSON:\n{json.dumps(raw_obj, ensure_ascii=False)}"
    )
    if backend == "agy":
        repaired_text, new_conv = _call_agy(
            repair_prompt,
            model=model,
            agy_bin=agy_bin,
            conversation_id=conversation_id,
        )
        if meta is not None and new_conv:
            meta["conversation_id"] = new_conv
    else:
        repaired_text = _call_gemini(api_key, [{"text": repair_prompt}], model=model)
    repaired_obj = _parse_json_object(repaired_text)
    spec2, errs2 = _check(repaired_obj)
    if spec2 is None or errs2:
        raise DraftError("Draft failed validation after retry: " + "; ".join(errs2[:5]))
    return spec2


def draft_spec(
    api_key: str,
    prompt: str,
    ingest: IngestResult | None = None,
    store: Any = None,
    profile: dict[str, Any] | None = None,
    model: str | None = None,
    *,
    backend: str | None = None,
    agy_bin: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Draft a validated, timmy-voice PageSpec from user text and optional ingested attachment."""
    chosen_backend = (backend or os.environ.get("NH_DRAFT_BACKEND") or "gemini").strip().lower()
    if chosen_backend == "auto":
        chosen_backend, auto_model = resolve_draft_backend("auto", api_key, agy_bin=agy_bin)
        if not model:
            model = auto_model

    user_text = (prompt or "").strip() or "Answer the questions in the attached file concisely as a handwritten sheet."
    if chosen_backend == "agy":
        text_sections = [SYSTEM_PROMPT]
        attachments: list[tuple[str, bytes]] = []
        labels: list[str] = []
        if ingest is not None:
            if ingest.text_context:
                text_sections.append(f"Attached source content:\n{ingest.text_context}")
            attachments = list(ingest.attachments or [])
            labels = list(getattr(ingest, "attachment_labels", None) or [])
        text_sections.append(f"Task:\n{user_text}")
        raw_text, conv_id = _call_agy(
            "\n\n".join(text_sections),
            attachments=attachments or None,
            attachment_labels=labels or None,
            model=model,
            agy_bin=agy_bin,
        )
        if meta is not None and conv_id:
            meta["conversation_id"] = conv_id
        raw_obj = _parse_json_object(raw_text)
        return _validate_or_repair(
            api_key,
            raw_obj,
            store=store,
            profile=profile,
            model=model,
            backend="agy",
            agy_bin=agy_bin,
            conversation_id=conv_id,
            meta=meta,
        )

    parts: list[dict[str, Any]] = []
    if ingest is not None:
        if ingest.text_context:
            parts.append({"text": f"Attached source content:\n{ingest.text_context}"})
        labels = getattr(ingest, "attachment_labels", None) or []
        for idx, (mime, blob) in enumerate(ingest.attachments):
            if idx < len(labels) and labels[idx]:
                parts.append({"text": labels[idx]})
            parts.append({
                "inline_data": {
                    "mime_type": mime,
                    "data": base64.b64encode(blob).decode("ascii"),
                }
            })
    parts.append({"text": f"Task:\n{user_text}"})

    raw_text = _call_gemini(api_key, parts, model=model)
    raw_obj = _parse_json_object(raw_text)
    return _validate_or_repair(api_key, raw_obj, store=store, profile=profile, model=model)


def revise_spec(
    api_key: str,
    current_spec: dict[str, Any],
    instruction: str,
    store: Any = None,
    profile: dict[str, Any] | None = None,
    model: str | None = None,
    *,
    backend: str | None = None,
    agy_bin: str | None = None,
    conversation_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Revise an existing PageSpec following a short phone edit instruction."""
    chosen_backend = (backend or os.environ.get("NH_DRAFT_BACKEND") or "gemini").strip().lower()
    if chosen_backend == "auto":
        chosen_backend, auto_model = resolve_draft_backend("auto", api_key, agy_bin=agy_bin)
        if not model:
            model = auto_model

    rev_body = (
        f"Revision instruction: {instruction.strip()}\n"
        "Preserve unaffected answers and keep semi-formal timmy-voice rules (zero em-dashes, no underscores outside $...$, "
        "no informal slang like cuma, doang, aja, gak, nggak, udah, banget, kayak, gimana, kalo, pake, emang, bikin, biar, sih, kok, dong, deh, gitu).\n"
        "Return ONLY the updated PageSpec JSON object.\n\n"
        f"Current PageSpec JSON:\n{json.dumps(current_spec, ensure_ascii=False)}"
    )
    if chosen_backend == "agy":
        conv_id: str | None = None
        if conversation_id:
            try:
                raw_text, conv_id = _call_agy(
                    rev_body,
                    model=model,
                    agy_bin=agy_bin,
                    conversation_id=conversation_id,
                )
            except (AgyAuthError, RateLimitError):
                raise
            except DraftError:
                raw_text, conv_id = _call_agy(
                    f"{SYSTEM_PROMPT}\n\n{rev_body}",
                    model=model,
                    agy_bin=agy_bin,
                )
        else:
            raw_text, conv_id = _call_agy(
                f"{SYSTEM_PROMPT}\n\n{rev_body}",
                model=model,
                agy_bin=agy_bin,
            )
        if meta is not None and conv_id:
            meta["conversation_id"] = conv_id
        raw_obj = _parse_json_object(raw_text)
        return _validate_or_repair(
            api_key,
            raw_obj,
            store=store,
            profile=profile,
            model=model,
            backend="agy",
            agy_bin=agy_bin,
            conversation_id=conv_id,
            meta=meta,
        )

    parts = [{"text": rev_body}]
    raw_text = _call_gemini(api_key, parts, model=model)
    raw_obj = _parse_json_object(raw_text)
    return _validate_or_repair(api_key, raw_obj, store=store, profile=profile, model=model)


def _count_words(spec: dict[str, Any]) -> int:
    total = 0
    for blk in spec.get("blocks") or []:
        if blk.get("kind") in ("text", "heading"):
            total += len((blk.get("text") or "").split())
    return total


def format_spec_preview(spec: dict[str, Any], max_chars: int = 3600) -> str:
    """Build a scannable plain-text preview safe for Telegram messages."""
    blocks = spec.get("blocks") or []
    lines = [
        f"Draft: {spec.get('title', 'Handwriting Note')}",
        f"{len(blocks)} block(s), ~{_count_words(spec)} words",
        "",
    ]
    for idx, blk in enumerate(blocks, start=1):
        kind = blk.get("kind")
        if kind == "heading":
            lines.append(f"[{idx}] {blk.get('text', '')}")
        elif kind == "text":
            lines.append(blk.get("text", ""))
        elif kind == "math":
            lines.append(f"[Math] {blk.get('latex', '')}")
        elif kind == "plot":
            expr = blk.get("expression") or f"{len(blk.get('series') or [])} pts"
            lines.append(f"[Plot] {expr} [{blk.get('xmin', -5)}, {blk.get('xmax', 5)}]")
        elif kind == "table":
            hdr = " | ".join(blk.get("headers") or [])
            lines.append(f"[Table] {hdr} ({len(blk.get('rows') or [])} rows)")
        elif kind == "tree":
            lines.append(f"[Tree] {(blk.get('root') or {}).get('label', 'root')}")
        elif kind == "diagram":
            lines.append(f"[Diagram] {len(blk.get('elements') or [])} element(s)")
        lines.append("")

    preview = "\n".join(lines).strip()
    if len(preview) > max_chars:
        preview = preview[: max_chars - 24].rstrip() + "\n... (preview truncated)"
    return preview
