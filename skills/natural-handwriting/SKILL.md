---
name: natural-handwriting
description: Generate personal handwritten notes, math, plots, tables, trees, and diagrams as PNG, vector PDF, or .slate-notebook from any directory using Timothy's NaturalHandwriting V21 hardened engine (Colab T4 GPU default with local CPU fallback).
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

- **Default data directory:** `$NATURAL_HANDWRITING_DATA` if set, otherwise `/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.local/timothy_run` (contains Timothy's V21 `personal_stroke_denoiser.pt` and profiles with 96 harvested personal symbols).
- **Execution backend:** Defaults to `--backend colab` (T4 GPU via `--colab-gpu T4`, optional `--colab-session <name>`) with automatic fallback to `--backend local` (CPU/local CUDA).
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
  --paper-theme yellow \
  --formats png,pdf,slate \
  --out-dir ./notes_out \
  --name lecture_notes \
  --json
```

Paper versions (both default to `lined`, `28px` spacing, `y=74` first baseline, `x=52..742` ruled width with darker header/footer rules and no red margin line):
- **Yellow (default):** `--paper-theme yellow` (`color: "#fef4c3"`, `lineColor: "#b4a36e"`, accent `"#8c7f56"`, matching `Basic Stats Final.pdf`).
- **White:** `--paper-theme white` (`color: "#fffefb"`, `lineColor: "#dce3e8"`, accent `"#acb1b5"`).
- Override style anytime with `--paper lined|grid|dotted|blank`.

### 3. Structured multi-block document (`--spec` or `--stdin`)

Write a JSON `PageSpec` file (or pipe via `--stdin`) supporting all 7 block kinds:

```json
{
  "title": "Linear Systems & Plots",
  "layout": "auto",
  "paper": { "style": "lined", "spacing": 28, "color": "#fef4c3", "lineColor": "#b4a36e" },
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

### Spatial Layout & V21+ Hardening Capabilities

- **Headless LaTeX & inline math:** `math` blocks (`{ "kind": "math", "latex": "\\frac{1}{n}\\sum_{i=1}^n x_i" }`) are automatically measured via `backend/math_layout.py` (supporting fractions, `\sqrt`, `\binom`, limits, `\bar`/`\overline`, stretchy delimiters, `pmatrix`/`bmatrix`/`cases`/`aligned`). Text, table cells, and diagram labels also support inline `$...$` LaTeX.
- **Single-line vs multi-line math on lined paper:** Single-line `math` blocks and inline `$...$` align directly onto ruled baselines inside one band (`rule * 0.76` above / `rule * 0.28` below, descenders clamped to `rule * 0.26`). Multi-line math (`\frac`, `\binom`, `\sum`, `\prod`, `\int`, matrices, `cases`, `\\`, or height `> 39px`) keeps its full natural height.
- **Gap discipline:** 0 blank lines between lines/blocks of the same numbered item (including `1.` heading -> `Step 1` -> `Step 2`, and collapsed `\n\n\n\n`), and a hard max of 2 blank lines between different top-level numbers (`1` in `compact`, `2` in `auto`, `1` from title to `#1`). Heading descenders are clamped to clear the next ruled line.
- **Full-line sentence wrapping:** Measured-width packing fills the full available width (`690px` single-column, column width on divided 2-column `layout.group` / `compact` pages). Do not insert manual mid-sentence `\n` breaks.
- **All-caps & identifiers:** Internal delimiters (`-()[]:;/+=`) split cleanly (`MAX-PRODUCT-SUBARRAY(A, n)`, `dp[i-1]`, `i-1`) while preserving negative numbers (`-9,04`) and decimals (`3.14`). All-caps words get uniform cap-height, level baselines, open spacing, strict Non-AR/neatness gates, single-capital stitched fallback, and 2D-touch multi-stroke merging (`D`, `P`, `Y`).
- **Standalone diagonal letters & periods:** Single-char diagonals (`X`, `V`, `W`, `Y`, `Z`) skip global slant shear; periods `.` render as compact baseline-anchored round dots everywhere (prose, trailing `step).`, standalone `.`, and math).
- **Plots:** Support `expressions` (multi-curve overlays with `style: "solid"|"dashed"` and legend), `shade` (hatched definite-integral regions), `points`, `vlines`/`hlines`, `mode: "line"|"scatter"|"bar"`, `grid: true`, `arrows: true`, `xLabel`, `yLabel`, and collision-free nice ticks.
- **Tables:** Support `columnAlign` (`"auto"|"left"|"center"|"right"`, auto-centering numeric/formula columns), `footer` summary row, and `borders` (`"open"|"full"|"horizontal"|"minimal"`).
- **Basic Drawings & Shapes:** Support `line`, `arrow`, `curved_arrow`, `double_arrow`, `dashed_line`, `dashed_arrow`, `rectangle`, `square`, `rounded`, `circle`, `ellipse`, `triangle`, `right_triangle`, `parallelogram`, `trapezoid`, `polygon` (`sides`/`points`), `diamond`, `brace`, `label`, `polyline`, `freehand`, `arc`, `right_angle`, `point`, `cube`, `cylinder`, `cone`, and `number_line`, with optional `fill: "none"|"hatch"|"crosshatch"` and `labelPos`.
- **Top-level `layout`:** `"auto"` (default, context-aware pairing & compact visuals), `"compact"` (denser 2-3 column problem sets with vertical dividers), or `"flow"` (classic single-column stack).
- **Per-block `layout` (optional):** `{ "role": "auto|prose|calculation|given|figure|summary|aside", "span": "auto|full|two-thirds|half|third", "align": "left|center|right", "group": "<name>", "breakBefore": false, "divider": false }`.
- **Keep diagrams tight:** Start diagram coordinates near `(0, 0)` (e.g. `260x140`) instead of `600x500` so they pair naturally beside calculations or notes.
- **Pair related blocks:** Give a compact diagram/plot/table and its adjacent calculation steps the same `layout.group` to keep them side-by-side. Lead-in captions (`Example 1:`, `Given:`, etc.) stay with their following figure/math block.

Run with `--spec` (pass `--backend local` to force local CPU/CUDA execution instead of Colab T4):

```bash
/home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/.venv/bin/python \
  /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting/scripts/render_handwriting.py \
  --spec ./spec.json --backend colab --colab-gpu T4 --formats png,pdf,slate --out-dir ./out --json
```

## Visual QA & Compatibility Rules

1. **Always visually inspect rendered PNGs** (e.g. via `read_file`) before delivering them to the user: check descender grounding (`p`, `y`, `g`), capital height vs lowercase, word spacing, number clarity, single-line math bounds, and period dots.
2. **`.slate-notebook` exports** are unwrapped `SlateDocument` JSON (A4 `794 x 1123` logical px; default yellow lined paper `#fef4c3` / `#b4a36e`, baseline `y=74`, margin `x=52..742`, spacing `28`; white version `#fffefb` / `#dce3e8`).
3. **Never write synthetic test data** into `.local/timothy_run`; pass `--data-dir /tmp/...` for isolated experiments.
4. **CPU runtime:** When falling back to `--backend local` on CPU, multi-block pages take ~1-5 minutes (PARSeq verification + diffusion). Always allow sufficient command timeout.
