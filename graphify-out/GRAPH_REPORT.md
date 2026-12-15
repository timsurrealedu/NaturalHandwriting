# Graph Report - NaturalHandwriting  (2026-12-16)

## Corpus Check
- 75 files · ~80,463 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 835 nodes · 1883 edges · 44 communities (37 shown, 7 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 67 edges (avg confidence: 0.6)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6746b3a5`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- model.ts
- InvalidInput
- package.json
- nn.py
- Builder
- neural.py
- ReferenceEditor
- PersonalStrokePen
- compilerOptions
- marks.py
- train_personal_writer.py
- use-local-dependencies.mjs
- workspace.spec.ts
- setup.sh
- TreePreview
- collect-notices.mjs
- train_personal_writer_v6.py
- launch.sh script
- package.py
- train_personal_writer_v5.py
- extract_flexcil_strokes.py
- train_personal_writer_v9.py
- NaturalHandwriting
- Agent guide
- NaturalHandwriting — Colab Pro Upgrade Walkthrough
- Verification, 2026-12-15
- NaturalHandwriting — Google Colab Pro Training Suite
- PROJECT.md
- SYNC-STATE.md
- train_personal_writer_v7.py
- train_personal_writer_v10.py
- train_personal_writer_v8.py
- DraftEditor.tsx
- App
- App.tsx
- pdfImport.ts
- train_personal_writer_v11.py

## God Nodes (most connected - your core abstractions)
1. `Builder` - 46 edges
2. `InvalidInput` - 44 edges
3. `PersonalStrokePen` - 37 edges
4. `page_spec()` - 35 edges
5. `Store` - 34 edges
6. `OcrAndAlignmentTests` - 29 edges
7. `WorkflowTests` - 26 edges
8. `decode_luhman_sequence()` - 21 edges
9. `stroke_neatness_score()` - 20 edges
10. `_harvest_v10_digits()` - 19 edges

## Surprising Connections (you probably didn't know these)
- `WorkflowTests` --uses--> `Jobs`  [INFERRED]
  tests/test_workflows.py → backend/generation.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v10.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v11.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v5.py → backend/neural.py

## Import Cycles
- None detected.

## Communities (44 total, 7 thin omitted)

### Community 0 - "model.ts"
Cohesion: 0.21
Nodes (17): exportNotebook(), pagePng(), pageSvg(), paperLines(), strokePath(), timelineCount(), DEFAULT_PAPER, Notebook (+9 more)

### Community 1 - "InvalidInput"
Cohesion: 0.06
Nodes (60): Any, import_profile(), export_profile_for_colab(), extract_hand_perturbation_profile(), Path, Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles…, Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift,…, Estimate personal hand speed, pressure variance, and micro-tremor from recorded… (+52 more)

### Community 2 - "package.json"
Cohesion: 0.04
Nodes (44): @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, dependencies, @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, pdf-lib (+36 more)

### Community 3 - "nn.py"
Cohesion: 0.10
Nodes (16): Layer, Model, AffineTransformLayer, ConvSubLayer, create_padding_mask(), DecoderLayer, DiffusionWriter, ff_network() (+8 more)

### Community 4 - "Builder"
Cohesion: 0.07
Nodes (10): Builder, Return geometric neatness score (0 is ideal, negative penalizes…, stroke_neatness_score(), page_spec(), Store, OcrAndAlignmentTests, Unit tests for PARSeq OCR matching, subword stitching, and descender-aware…, _strokes_to_deltas() (+2 more)

### Community 5 - "neural.py"
Cohesion: 0.10
Nodes (28): Semantic page layout followed by personalized, seeded stroke synthesis., Local handwriting, reference learning, and notebook service., available(), build_writer(), EngineUnavailable, find_array(), h5_arrays(), InvalidText (+20 more)

### Community 6 - "ReferenceEditor"
Cohesion: 0.27
Nodes (12): clamp(), rasterPayload(), ReferenceEditor(), choose(), cropped(), cropPoint(), drawSamples(), endStroke() (+4 more)

### Community 7 - "PersonalStrokePen"
Cohesion: 0.05
Nodes (108): _decode_clean_polylines(), _default_hub_dir(), _digit_component_slant(), _edit_distance(), get_verifier(), is_available(), match_target(), Path (+100 more)

### Community 8 - "compilerOptions"
Cohesion: 0.10
Nodes (19): DOM, DOM.Iterable, ES2022, src, vite/client, compilerOptions, allowImportingTsExtensions, esModuleInterop (+11 more)

### Community 9 - "marks.py"
Cohesion: 0.10
Nodes (27): arc(), _catmull_rom_1d(), humanize_neural_paths(), line(), polyline(), quadratic_curve(), Geometric stroke constructions and sampled personal symbol trajectories., Resample a polyline at approximately uniform arc-length intervals. (+19 more)

### Community 10 - "train_personal_writer.py"
Cohesion: 0.15
Nodes (14): collate_batch(), decode_and_render_sheet(), DynamicHandwritingDataset, filter_leading_speck(), generate_cfg(), is_attn_or_emb(), main(), prep_style_tensors() (+6 more)

### Community 11 - "use-local-dependencies.mjs"
Cohesion: 0.33
Nodes (4): manifest, seen, source, target

### Community 13 - "setup.sh"
Cohesion: 0.50
Nodes (3): setup.sh script, UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR

### Community 14 - "TreePreview"
Cohesion: 0.67
Nodes (3): TreePreview(), layout(), measure()

### Community 16 - "train_personal_writer_v6.py"
Cohesion: 0.14
Nodes (15): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), main() (+7 more)

### Community 26 - "train_personal_writer_v5.py"
Cohesion: 0.15
Nodes (14): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn_or_emb(), main(), prep_style_tensors() (+6 more)

### Community 27 - "extract_flexcil_strokes.py"
Cohesion: 0.30
Nodes (11): _cubic_bezier(), extract_bands_from_page(), main(), _order_band_strokes(), parse_pdf_vector_pages(), Path, Extract chronological vector pen strokes per text line from Flexcil PDFs., Preserve natural writing order while fixing large backward jumps (>45pt). (+3 more)

### Community 28 - "train_personal_writer_v9.py"
Cohesion: 0.14
Nodes (17): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number(), main() (+9 more)

### Community 29 - "NaturalHandwriting"
Cohesion: 0.20
Nodes (9): Compose and write, Data and development, Exports and Slate, Install the local pen and chat models, Model provenance, NaturalHandwriting, Open the app, Tablet access (+1 more)

### Community 30 - "Agent guide"
Cohesion: 0.33
Nodes (5): Agent guide, Models and implementation, Product requirements, Setup and checks, Workspace and compatibility

### Community 31 - "NaturalHandwriting — Colab Pro Upgrade Walkthrough"
Cohesion: 0.40
Nodes (4): How to Use, NaturalHandwriting — Colab Pro Upgrade Walkthrough, Verification Results, What Was Added

### Community 32 - "Verification, 2026-12-15"
Cohesion: 0.50
Nodes (3): Interface review (2026-10-04), Model gate, Verification, 2026-12-15

### Community 36 - "train_personal_writer_v7.py"
Cohesion: 0.14
Nodes (15): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), main() (+7 more)

### Community 37 - "train_personal_writer_v10.py"
Cohesion: 0.14
Nodes (17): CleanDigitsDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number() (+9 more)

### Community 38 - "train_personal_writer_v8.py"
Cohesion: 0.14
Nodes (15): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), main() (+7 more)

### Community 39 - "DraftEditor.tsx"
Cohesion: 0.12
Nodes (14): DraftEditor(), FormulaPreview(), outlineToTree(), TableEditor(), TreeEditor(), treeToOutline(), compileSpec(), formulaHtml() (+6 more)

### Community 40 - "App"
Cohesion: 0.28
Nodes (14): api(), download(), fileData(), saveBlob(), App(), compose(), createProfile(), exportPage() (+6 more)

### Community 41 - "App.tsx"
Cohesion: 0.21
Nodes (9): Tab, Dialog(), Health, Job, NotebookSummary, Point, Profile, LoadedPdf (+1 more)

### Community 42 - "pdfImport.ts"
Cohesion: 0.27
Nodes (8): applyTransform(), clipToBox(), DrawOPS, loadPdfDocument(), extractVectorHints(), PdfRenderResult, sampleCubic(), VectorStroke

### Community 43 - "train_personal_writer_v11.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number(), main() (+10 more)

## Knowledge Gaps
- **80 isolated node(s):** `name`, `version`, `private`, `type`, `node` (+75 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PersonalStrokePen` connect `PersonalStrokePen` to `InvalidInput`, `Builder`, `neural.py`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._
- **Why does `Builder` connect `Builder` to `InvalidInput`, `neural.py`, `PersonalStrokePen`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Why does `Store` connect `Builder` to `InvalidInput`, `neural.py`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `Builder` (e.g. with `EngineUnavailable` and `NeuralPen`) actually correct?**
  _`Builder` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `InvalidInput` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`InvalidInput` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 15 inferred relationships involving `PersonalStrokePen` (e.g. with `Builder` and `EngineUnavailable`) actually correct?**
  _`PersonalStrokePen` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Are the 6 inferred relationships involving `Store` (e.g. with `export_profile_for_colab()` and `Service`) actually correct?**
  _`Store` has 6 INFERRED edges - model-reasoned connections that need verification._