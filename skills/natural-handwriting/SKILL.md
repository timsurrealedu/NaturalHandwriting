---
name: natural-handwriting
description: Generate personal handwritten notes, math, plots, tables, trees, and diagrams as PNG, vector PDF, or .slate-notebook from any directory using Timothy's local NaturalHandwriting V18 engine.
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

- **Default data directory:** `$NATURAL_HANDWRITING_DATA` if set, otherwise `/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.local/timothy_run` (contains Timothy's V18 `personal_stroke_denoiser.pt` and profiles with 23 harvested personal math symbols).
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
  "layout": "auto",
  "paper": { "style": "grid", "spacing": 24, "color": "#fcfcf9", "lineColor": "#dce3ec" },
  "blocks": [
    { "kind": "heading", "text": "Summary" },
    { "kind": "text", "text": "Smallest positive integer with 12 divisors is 60." },
    { "kind": "math", "latex": "y = 2x + 1", "display": true },
    { "kind": "plot", "expression": "sin(x)", "xmin": -6.28, "xmax": 6.28, "labels": true },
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
      "elements": [
        { "shape": "rounded", "x": 0, "y": 0, "width": 120, "height": 48, "label": "Client" },
        { "shape": "arrow", "x": 120, "y": 24, "width": 70, "height": 0, "label": "LAN" },
        { "shape": "rounded", "x": 190, "y": 0, "width": 120, "height": 48, "label": "PC" }
      ]
    }
  ]
}
```

### Spatial Layout & V17 Capabilities

- **Headless LaTeX & inline math:** `math` blocks (`{ "kind": "math", "latex": "\\frac{1}{n}\\sum_{i=1}^n x_i" }`) are automatically measured via `backend/math_layout.py` (supporting fractions, `\sqrt`, `\binom`, limits, `\bar`/`\overline`, stretchy delimiters, `pmatrix`/`bmatrix`/`cases`/`aligned`). Text, table cells, and diagram labels also support inline `$...$` LaTeX.
- **Plots:** Support `expressions` (multi-curve overlays with `style: "solid"|"dashed"` and legend), `shade` (hatched definite-integral regions), `points`, `vlines`/`hlines`, `mode: "line"|"scatter"|"bar"`, `grid: true`, `arrows: true`, `xLabel`, `yLabel`, and collision-free nice ticks.
- **Tables:** Support `columnAlign` (`"auto"|"left"|"center"|"right"`, auto-centering numeric/formula columns), `footer` summary row, and `borders` (`"open"|"full"|"horizontal"|"minimal"`).
- **Basic Drawings & Shapes:** Support `line`, `arrow`, `curved_arrow`, `double_arrow`, `dashed_line`, `dashed_arrow`, `rectangle`, `square`, `rounded`, `circle`, `ellipse`, `triangle`, `right_triangle`, `parallelogram`, `trapezoid`, `polygon` (`sides`/`points`), `diamond`, `brace`, `label`, `polyline`, `freehand`, `arc`, `right_angle`, `point`, `cube`, `cylinder`, `cone`, and `number_line`, with optional `fill: "none"|"hatch"|"crosshatch"` and `labelPos`.
- **Top-level `layout`:** `"auto"` (default, context-aware pairing & compact visuals), `"compact"` (denser 2–3 column problem sets with vertical dividers), or `"flow"` (classic single-column stack).
- **Per-block `layout` (optional):** `{ "role": "auto|prose|calculation|given|figure|summary|aside", "span": "auto|full|two-thirds|half|third", "align": "left|center|right", "group": "<name>", "breakBefore": false, "divider": false }`.
- **Keep diagrams tight:** Start diagram coordinates near `(0, 0)` (e.g. `260×140`) instead of `600×500` so they pair naturally beside calculations or notes.
- **Pair related blocks:** Give a compact diagram/plot/table and its adjacent calculation steps the same `layout.group` to keep them side-by-side. Lead-in captions (`Example 1:`, `Given:`, etc.) stay with their following figure/math block.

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
