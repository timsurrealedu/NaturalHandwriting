"""Gemini Free Tier PageSpec drafter with baked-in timmy-voice rules and deterministic sanitizer."""
from __future__ import annotations

import base64
import copy
import json
import os
import re
from typing import Any
import urllib.error
import urllib.request

from backend.generation import validate_spec_for_render
from backend.schema import InvalidInput, page_spec
from .ingest import IngestResult

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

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


def _validate_or_repair(
    api_key: str,
    raw_obj: dict[str, Any],
    store: Any = None,
    profile: dict[str, Any] | None = None,
    model: str | None = None,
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
) -> dict[str, Any]:
    """Draft a validated, timmy-voice PageSpec from user text and optional ingested attachment."""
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
    user_text = (prompt or "").strip() or "Answer the questions in the attached file concisely as a handwritten sheet."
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
) -> dict[str, Any]:
    """Revise an existing PageSpec following a short phone edit instruction."""
    parts = [{
        "text": (
            f"Revision instruction: {instruction.strip()}\n"
            "Preserve unaffected answers and keep semi-formal timmy-voice rules (zero em-dashes, no underscores outside $...$, "
            "no informal slang like cuma, doang, aja, gak, nggak, udah, banget, kayak, gimana, kalo, pake, emang, bikin, biar, sih, kok, dong, deh, gitu).\n\n"
            f"Current PageSpec JSON:\n{json.dumps(current_spec, ensure_ascii=False)}"
        )
    }]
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
