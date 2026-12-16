# Graph Report - NaturalHandwriting  (2026-12-16)

## Corpus Check
- 86 files · ~107,150 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1047 nodes · 2407 edges · 54 communities (46 shown, 8 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 86 edges (avg confidence: 0.6)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4481ebcc`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- NotebookPreview.tsx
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
- model.ts
- App
- App.tsx
- ReferenceEditor.tsx
- train_personal_writer_v11.py
- train_personal_writer_v14.py
- build_v14_HEXi_dataset.py
- train_personal_writer_v12.py
- layout.py
- DraftEditor
- train_personal_writer_v13.py
- TableEditor
- render_handwriting.py
- RenderCliTests
- Quick Usage

## God Nodes (most connected - your core abstractions)
1. `Builder` - 58 edges
2. `page_spec()` - 50 edges
3. `Store` - 49 edges
4. `InvalidInput` - 47 edges
5. `PersonalStrokePen` - 46 edges
6. `OcrAndAlignmentTests` - 39 edges
7. `decode_luhman_sequence()` - 35 edges
8. `stroke_neatness_score()` - 28 edges
9. `_strokes_to_deltas()` - 26 edges
10. `WorkflowTests` - 26 edges

## Surprising Connections (you probably didn't know these)
- `WorkflowTests` --uses--> `Jobs`  [INFERRED]
  tests/test_workflows.py → backend/generation.py
- `main()` --calls--> `build_writer()`  [INFERRED]
  scripts/train_personal_writer_v13.py → backend/neural.py
- `main()` --calls--> `build_writer()`  [INFERRED]
  scripts/train_personal_writer_v14.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer.py → backend/neural.py
- `main()` --calls--> `load_writer()`  [INFERRED]
  scripts/train_personal_writer_v10.py → backend/neural.py

## Import Cycles
- None detected.

## Communities (54 total, 8 thin omitted)

### Community 0 - "NotebookPreview.tsx"
Cohesion: 0.22
Nodes (15): download(), saveBlob(), exportPage(), exportNotebook(), pagePng(), pageSvg(), paperLines(), strokePath() (+7 more)

### Community 1 - "InvalidInput"
Cohesion: 0.05
Nodes (69): import_profile(), export_profile_for_colab(), extract_hand_perturbation_profile(), Any, Path, Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles…, Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift,…, Estimate personal hand speed, pressure variance, and micro-tremor from recorded… (+61 more)

### Community 2 - "package.json"
Cohesion: 0.04
Nodes (44): @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, dependencies, @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, pdf-lib (+36 more)

### Community 3 - "nn.py"
Cohesion: 0.10
Nodes (16): Layer, Model, AffineTransformLayer, ConvSubLayer, create_padding_mask(), DecoderLayer, DiffusionWriter, ff_network() (+8 more)

### Community 4 - "Builder"
Cohesion: 0.06
Nodes (12): Builder, LayoutSlot, Return geometric neatness score (0 is ideal, negative penalizes…, stroke_neatness_score(), page_spec(), Store, MultiColumnRegenerationTests, OcrAndAlignmentTests (+4 more)

### Community 5 - "neural.py"
Cohesion: 0.10
Nodes (20): available(), build_writer(), EngineUnavailable, find_array(), h5_arrays(), InvalidText, load_image_encoder(), load_writer() (+12 more)

### Community 6 - "ReferenceEditor"
Cohesion: 0.27
Nodes (12): clamp(), rasterPayload(), ReferenceEditor(), choose(), cropped(), cropPoint(), drawSamples(), endStroke() (+4 more)

### Community 7 - "PersonalStrokePen"
Cohesion: 0.05
Nodes (121): _decode_clean_polylines(), _default_hub_dir(), _digit_component_slant(), _edit_distance(), get_verifier(), is_available(), match_target(), Path (+113 more)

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
Cohesion: 0.18
Nodes (10): Compose and write, Cross-project CLI & reusable skill, Data and development, Exports and Slate, Install the local pen and chat models, Model provenance, NaturalHandwriting, Open the app (+2 more)

### Community 30 - "Agent guide"
Cohesion: 0.33
Nodes (5): Agent guide, Models and implementation, Product requirements, Setup and checks, Workspace and compatibility

### Community 31 - "NaturalHandwriting — Colab Pro Upgrade Walkthrough"
Cohesion: 0.40
Nodes (4): How to Use, NaturalHandwriting — Colab Pro Upgrade Walkthrough, Verification Results, What Was Added

### Community 32 - "Verification, 2026-12-15"
Cohesion: 0.40
Nodes (4): Interface review (2026-10-04), Known issues, Model gate, Verification, 2026-12-15

### Community 36 - "train_personal_writer_v7.py"
Cohesion: 0.14
Nodes (15): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), main() (+7 more)

### Community 37 - "train_personal_writer_v10.py"
Cohesion: 0.14
Nodes (17): CleanDigitsDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number() (+9 more)

### Community 38 - "train_personal_writer_v8.py"
Cohesion: 0.14
Nodes (15): CleanHandwritingDataset, collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), main() (+7 more)

### Community 39 - "model.ts"
Cohesion: 0.14
Nodes (19): FormulaPreview(), outlineToTree(), TreeEditor(), treeToOutline(), compileSpec(), formulaHtml(), formulaLayout(), Block (+11 more)

### Community 40 - "App"
Cohesion: 0.36
Nodes (11): api(), fileData(), App(), compose(), createProfile(), openNotebook(), poll(), restoreProfile() (+3 more)

### Community 41 - "App.tsx"
Cohesion: 0.20
Nodes (8): Tab, Dialog(), DEFAULT_PAPER, Health, Job, Notebook, NotebookSummary, Paper

### Community 42 - "ReferenceEditor.tsx"
Cohesion: 0.18
Nodes (12): Point, Profile, applyTransform(), clipToBox(), DrawOPS, LoadedPdf, loadPdfDocument(), extractVectorHints() (+4 more)

### Community 43 - "train_personal_writer_v11.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number(), main() (+10 more)

### Community 44 - "train_personal_writer_v14.py"
Cohesion: 0.14
Nodes (12): collate_batch(), is_attn(), is_emb(), _is_pure_number(), main(), Dataset, ndarray, Path (+4 more)

### Community 45 - "build_v14_HEXi_dataset.py"
Cohesion: 0.25
Nodes (17): _descenders_grounded(), _is_clean_lower_f(), main(), _make_record(), _organic_vary_i(), _polylines_to_seq_with_base(), ndarray, Path (+9 more)

### Community 46 - "train_personal_writer_v12.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), Fix57Dataset, generate_cfg(), is_attn(), is_emb(), _is_pure_number() (+10 more)

### Community 47 - "layout.py"
Cohesion: 0.12
Nodes (27): _aligned_x(), analyze_block(), _balance_contiguous(), Band, BlockProfile, Column, diagram_bbox(), estimate_block_height() (+19 more)

### Community 48 - "DraftEditor"
Cohesion: 0.67
Nodes (3): DraftEditor(), change(), updateLayout()

### Community 49 - "train_personal_writer_v13.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number(), main() (+10 more)

### Community 52 - "render_handwriting.py"
Cohesion: 0.23
Nodes (19): Namespace, RuntimeError, _blend_rgb(), default_data_dir(), export_vector_pdf(), _has_personal_checkpoint(), _hex_rgb(), list_profiles() (+11 more)

### Community 57 - "RenderCliTests"
Cohesion: 0.18
Nodes (3): _fake_pages(), FakeBuilder, RenderCliTests

### Community 60 - "Quick Usage"
Cohesion: 0.22
Nodes (8): 1. List available profiles, 2. Quick text note (PNG + PDF), 3. Structured multi-block document (`--spec` or `--stdin`), Executable Paths, NaturalHandwriting Cross-Project Skill, Quick Usage, Spatial Layout & Space Efficiency, Visual QA & Compatibility Rules

## Knowledge Gaps
- **89 isolated node(s):** `name`, `version`, `private`, `type`, `node` (+84 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PersonalStrokePen` connect `PersonalStrokePen` to `InvalidInput`, `build_v14_HEXi_dataset.py`, `Builder`, `neural.py`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Why does `Builder` connect `Builder` to `InvalidInput`, `render_handwriting.py`, `neural.py`, `PersonalStrokePen`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Why does `Store` connect `Builder` to `InvalidInput`, `render_handwriting.py`, `neural.py`, `RenderCliTests`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `Builder` (e.g. with `LayoutSlot` and `EngineUnavailable`) actually correct?**
  _`Builder` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Are the 10 inferred relationships involving `Store` (e.g. with `export_profile_for_colab()` and `Service`) actually correct?**
  _`Store` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Are the 6 inferred relationships involving `InvalidInput` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`InvalidInput` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 19 inferred relationships involving `PersonalStrokePen` (e.g. with `Builder` and `EngineUnavailable`) actually correct?**
  _`PersonalStrokePen` has 19 INFERRED edges - model-reasoned connections that need verification._