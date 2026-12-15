# Graph Report - NaturalHandwriting  (2026-12-15)

## Corpus Check
- 67 files · ~54,011 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 644 nodes · 1354 edges · 38 communities (31 shown, 7 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 47 edges (avg confidence: 0.6)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0fda1ba0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- App.tsx
- InvalidInput
- package.json
- nn.py
- Builder
- generation.py
- ReferenceEditor
- build_v7_numbers_w_dataset.py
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
- Store
- NaturalHandwriting
- Agent guide
- NaturalHandwriting — Colab Pro Upgrade Walkthrough
- Verification, 2026-12-15
- NaturalHandwriting — Google Colab Pro Training Suite
- PROJECT.md
- SYNC-STATE.md
- train_personal_writer_v7.py
- verify_model.py

## God Nodes (most connected - your core abstractions)
1. `InvalidInput` - 44 edges
2. `Builder` - 37 edges
3. `page_spec()` - 26 edges
4. `Store` - 25 edges
5. `WorkflowTests` - 25 edges
6. `PersonalStrokePen` - 24 edges
7. `Service` - 16 edges
8. `text()` - 15 edges
9. `Jobs` - 14 edges
10. `App()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `OcrAndAlignmentTests` --uses--> `Builder`  [INFERRED]
  tests/test_ocr_and_alignment.py → backend/generation.py
- `WorkflowTests` --uses--> `Jobs`  [INFERRED]
  tests/test_workflows.py → backend/generation.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v5.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v6.py → backend/neural.py

## Import Cycles
- None detected.

## Communities (38 total, 7 thin omitted)

### Community 0 - "App.tsx"
Cohesion: 0.07
Nodes (53): api(), download(), fileData(), saveBlob(), App(), compose(), createProfile(), exportPage() (+45 more)

### Community 1 - "InvalidInput"
Cohesion: 0.06
Nodes (61): Any, import_profile(), export_profile_for_colab(), extract_hand_perturbation_profile(), Path, Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles…, Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift,…, Estimate personal hand speed, pressure variance, and micro-tremor from recorded… (+53 more)

### Community 2 - "package.json"
Cohesion: 0.04
Nodes (44): @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, dependencies, @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, pdf-lib (+36 more)

### Community 3 - "nn.py"
Cohesion: 0.10
Nodes (16): Layer, Model, AffineTransformLayer, ConvSubLayer, create_padding_mask(), DecoderLayer, DiffusionWriter, ff_network() (+8 more)

### Community 4 - "Builder"
Cohesion: 0.13
Nodes (3): Builder, graph_spec(), WorkflowTests

### Community 5 - "generation.py"
Cohesion: 0.10
Nodes (24): Semantic page layout followed by personalized, seeded stroke synthesis., Local handwriting, reference learning, and notebook service., available(), build_writer(), EngineUnavailable, find_array(), h5_arrays(), InvalidText (+16 more)

### Community 6 - "ReferenceEditor"
Cohesion: 0.13
Nodes (21): applyTransform(), clipToBox(), DrawOPS, LoadedPdf, loadPdfDocument(), extractVectorHints(), PdfRenderResult, sampleCubic() (+13 more)

### Community 7 - "build_v7_numbers_w_dataset.py"
Cohesion: 0.10
Nodes (49): _decode_clean_polylines(), _default_hub_dir(), _edit_distance(), get_verifier(), is_available(), Path, Optional lazy-loaded PARSeq OCR verifier for closed-loop handwriting rejection…, Return True if optional PARSeq verifier dependencies are importable without… (+41 more)

### Community 8 - "compilerOptions"
Cohesion: 0.10
Nodes (19): DOM, DOM.Iterable, ES2022, src, vite/client, compilerOptions, allowImportingTsExtensions, esModuleInterop (+11 more)

### Community 9 - "marks.py"
Cohesion: 0.18
Nodes (12): arc(), humanize_neural_paths(), line(), polyline(), Geometric stroke constructions and sampled personal symbol trajectories., Apply subtle organic baseline tilt, drift, slant jitter, and scale variation to…, Organic hand-drawn closed ellipse with slight radius asymmetry and overlap/gap., Hand-drawn polygon edges with per-corner jitter and optional slight line… (+4 more)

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

### Community 28 - "Store"
Cohesion: 0.14
Nodes (8): match_target(), Return geometric neatness score (0 is ideal, negative penalizes…, Check whether OCR prediction matches target with strict typo/digit/case rules.…, stroke_neatness_score(), Store, OcrAndAlignmentTests, Unit tests for PARSeq OCR matching, subword stitching, and descender-aware…, _strokes_to_deltas()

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

### Community 37 - "verify_model.py"
Cohesion: 0.36
Nodes (8): data_root(), download(), git_sha(), main(), Download original weights atomically; never replace a good file with a partial…, sha256(), main(), CPU numerical parity with the unmodified, pinned upstream TensorFlow writer.…

## Knowledge Gaps
- **80 isolated node(s):** `name`, `version`, `private`, `type`, `node` (+75 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Builder` connect `Builder` to `InvalidInput`, `Store`, `generation.py`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Why does `InvalidInput` connect `InvalidInput` to `Builder`, `generation.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Why does `PersonalStrokePen` connect `generation.py` to `InvalidInput`, `Builder`, `Store`, `build_v7_numbers_w_dataset.py`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `InvalidInput` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`InvalidInput` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 6 inferred relationships involving `Builder` (e.g. with `EngineUnavailable` and `NeuralPen`) actually correct?**
  _`Builder` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 6 inferred relationships involving `Store` (e.g. with `export_profile_for_colab()` and `Service`) actually correct?**
  _`Store` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `WorkflowTests` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`WorkflowTests` has 5 INFERRED edges - model-reasoned connections that need verification._