---
name: natural-handwriting
description: Generate personal handwritten notes, math, plots, tables, trees, and diagrams as PNG, vector PDF, or .slate-notebook from any directory using Timothy's local NaturalHandwriting V14 engine.
---

# NaturalHandwriting Cross-Project Skill

Use this skill whenever the user wants to generate natural personal handwriting (prose in English/Indonesian, math notation, function plots, open tables, top-down trees, or technical diagrams) from **any** working directory or project.

## Executable Paths

Always invoke the project-local Python 3.11 environment and CLI by absolute path so it works from any directory:

```bash
/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.venv/bin/python \
  /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/scripts/render_handwriting.py \
  --help
```

- **Default data directory:** `$NATURAL_HANDWRITING_DATA` if set, otherwise `/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.local/timothy_run` (contains Timothy's V14 `personal_stroke_denoiser.pt` and profiles).
- **Profile auto-selection:** Automatically picks the first profile with `personal_stroke_denoiser.pt` unless `--profile <id-or-name>` is passed.

## Quick Usage

### 1. List available profiles

```bash
/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.venv/bin/python \
  /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/scripts/render_handwriting.py \
  --list-profiles --json
```

### 2. Quick text note (PNG + PDF)

```bash
/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.venv/bin/python \
  /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/scripts/render_handwriting.py \
  --title "Lecture Notes" \
  --text "Probability and Security review.\n\nAuthentication confirms who you are." \
  --paper lined \
  --formats png,pdf,slate \
  --out-dir ./notes_out \
  --name lecture_notes \
  --json
```

### 3. Structured multi-block document (`--spec` or `--stdin`)

Write a JSON `PageSpec` file (or pipe via `--stdin`) supporting all 7 block kinds:

```json
{
  "title": "Linear Systems & Plots",
  "paper": { "style": "grid", "spacing": 24, "color": "#fcfcf9", "lineColor": "#dce3ec" },
  "blocks": [
    { "kind": "heading", "text": "Summary" },
    { "kind": "text", "text": "Smallest positive integer with 12 divisors is 60." },
    { "kind": "math", "latex": "y = 2x + 1", "display": true },
    { "kind": "plot", "expression": "sin(x)", "xMin": -6.28, "xMax": 6.28, "yLabel": "y", "xLabel": "x" },
    {
      "kind": "table",
      "headers": ["Threat", "Impact", "Mitigation"],
      "rows": [["Exposure", "Confidentiality", "Access Control"]]
    },
    {
      "kind": "tree",
      "root": { "label": "Security", "children": [{ "label": "CIA" }, { "label": "Auth" }] }
    },
    {
      "kind": "diagram",
      "nodes": [{ "id": "a", "label": "Client", "x": 80, "y": 60 }, { "id": "b", "label": "PC", "x": 300, "y": 60 }],
      "edges": [{ "from": "a", "to": "b", "label": "LAN" }]
    }
  ]
}
```

Run with `--spec`:

```bash
/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.venv/bin/python \
  /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/scripts/render_handwriting.py \
  --spec ./spec.json --formats png,pdf,slate --out-dir ./out --json
```

## Visual QA & Compatibility Rules

1. **Always visually inspect rendered PNGs** (e.g. via `read_file`) before delivering them to the user—check descender grounding (`p`, `y`, `g`), capital height vs lowercase, word spacing, and number clarity.
2. **`.slate-notebook` exports** are unwrapped `SlateDocument` JSON (A4 `794 x 1123` logical px; lined paper baseline `y=74`, margin `x=52`; grid spacing `24`).
3. **Never write synthetic test data** into `.local/timothy_run`; pass `--data-dir /tmp/...` for isolated experiments.
4. **CPU runtime:** Multi-block pages take ~1–5 minutes on CPU (PARSeq verification + diffusion). Always allow sufficient command timeout.
