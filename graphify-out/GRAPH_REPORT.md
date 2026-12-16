# Graph Report - NaturalHandwriting  (2026-12-16)

## Corpus Check
- 84 files · ~101,775 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 994 nodes · 2257 edges · 62 communities (54 shown, 8 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 82 edges (avg confidence: 0.6)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6799abe7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- model.ts
- references.py
- package.json
- nn.py
- Builder
- neural.py
- ReferenceEditor
- build_vector_training_data.py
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
- train_personal_writer_v14.py
- build_v14_HEXi_dataset.py
- train_personal_writer_v12.py
- build_v8_numbers_symbols_dataset.py
- build_v9_math_numbers_dataset.py
- train_personal_writer_v13.py
- PersonalStrokePen
- Service
- render_handwriting.py
- ocr_verifier.py
- InvalidInput
- verify_model.py
- decode_luhman_sequence
- RenderCliTests
- test_workflows.py
- Jobs
- NaturalHandwriting Cross-Project Skill
- create.py

## God Nodes (most connected - your core abstractions)
1. `Builder` - 53 edges
2. `PersonalStrokePen` - 46 edges
3. `Store` - 46 edges
4. `InvalidInput` - 44 edges
5. `page_spec()` - 42 edges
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

## Communities (62 total, 8 thin omitted)

### Community 0 - "model.ts"
Cohesion: 0.21
Nodes (17): exportNotebook(), pagePng(), pageSvg(), paperLines(), strokePath(), timelineCount(), DEFAULT_PAPER, Notebook (+9 more)

### Community 1 - "references.py"
Cohesion: 0.12
Nodes (24): import_profile(), extract_hand_perturbation_profile(), Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles…, Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift,…, Estimate personal hand speed, pressure variance, and micro-tremor from recorded…, strokes_to_relative_steps(), add_batch_references(), add_reference() (+16 more)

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
Cohesion: 0.14
Nodes (21): Semantic page layout followed by personalized, seeded stroke synthesis., slate_document(), Local handwriting, reference learning, and notebook service., available(), build_writer(), EngineUnavailable, find_array(), h5_arrays() (+13 more)

### Community 6 - "ReferenceEditor"
Cohesion: 0.27
Nodes (12): clamp(), rasterPayload(), ReferenceEditor(), choose(), cropped(), cropPoint(), drawSamples(), endStroke() (+4 more)

### Community 7 - "build_vector_training_data.py"
Cohesion: 0.16
Nodes (34): Decode (T, 3) [dx, dy, lift] Luhman strokes into a crisp white-background RGB…, render_strokes_for_ocr(), main(), _passes_clean_filter(), Path, Build V5 PARSeq-purified dataset and Colab training bundle., _render_qa_grid(), _extract_candidate_tokens() (+26 more)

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

### Community 44 - "train_personal_writer_v14.py"
Cohesion: 0.14
Nodes (12): collate_batch(), is_attn(), is_emb(), _is_pure_number(), main(), Dataset, ndarray, Path (+4 more)

### Community 45 - "build_v14_HEXi_dataset.py"
Cohesion: 0.25
Nodes (17): _descenders_grounded(), _is_clean_lower_f(), main(), _make_record(), _organic_vary_i(), _polylines_to_seq_with_base(), ndarray, Path (+9 more)

### Community 46 - "train_personal_writer_v12.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), Fix57Dataset, generate_cfg(), is_attn(), is_emb(), _is_pure_number() (+10 more)

### Community 47 - "build_v8_numbers_symbols_dataset.py"
Cohesion: 0.16
Nodes (27): get_verifier(), Return process-wide cached WordVerifier instance., _compose_v11_token(), main(), ndarray, Random, Build V11 airy multi-digit numbers dataset reusing spotless V10 digits with…, _has_clean_5_roof() (+19 more)

### Community 48 - "build_v9_math_numbers_dataset.py"
Cohesion: 0.14
Nodes (27): _digit_component_slant(), Return signed slant (x_top - x_bot) / h in y-down coords (+ = top leans right)., _harvest_v10_digits(), _passes_v10_digit_geometry(), _prune_digit_outliers(), ndarray, _raster_vec_28(), Build V10 purified math & numbers dataset with strict 0-9 structural gates,… (+19 more)

### Community 49 - "train_personal_writer_v13.py"
Cohesion: 0.13
Nodes (18): collate_batch(), decode_and_render_sheet(), filter_leading_speck(), generate_cfg(), is_attn(), is_emb(), _is_pure_number(), main() (+10 more)

### Community 50 - "PersonalStrokePen"
Cohesion: 0.16
Nodes (9): PersonalStrokePen, Runs a user's Colab-trained personal stroke checkpoint (Luhman Writer v1 or…, _compose_number(), main(), ndarray, Path, Random, _render_qa() (+1 more)

### Community 51 - "Service"
Cohesion: 0.16
Nodes (12): export_profile_for_colab(), Any, Path, Export both recorded stroke sequences and cropped scanned line images into a…, authorized(), fastapi_app(), handle(), local_peer() (+4 more)

### Community 52 - "render_handwriting.py"
Cohesion: 0.26
Nodes (17): Namespace, RuntimeError, _blend_rgb(), default_data_dir(), export_vector_pdf(), _has_personal_checkpoint(), _hex_rgb(), list_profiles() (+9 more)

### Community 53 - "ocr_verifier.py"
Cohesion: 0.18
Nodes (13): _decode_clean_polylines(), _default_hub_dir(), _edit_distance(), is_available(), match_target(), Path, Optional lazy-loaded PARSeq OCR verifier for closed-loop handwriting rejection…, Return True if optional PARSeq verifier dependencies are importable without… (+5 more)

### Community 54 - "InvalidInput"
Cohesion: 0.31
Nodes (13): annotate(), compose(), _parse_tree_command(), Local vision/chat composition into a reviewed scene, with explicit direct…, request(), status(), update_profile_settings(), InvalidInput (+5 more)

### Community 55 - "verify_model.py"
Cohesion: 0.36
Nodes (8): data_root(), download(), git_sha(), main(), Download original weights atomically; never replace a good file with a partial…, sha256(), main(), CPU numerical parity with the unmodified, pinned upstream TensorFlow writer.…

### Community 56 - "decode_luhman_sequence"
Cohesion: 0.35
Nodes (10): main(), Path, _render_v10_digits_qa(), main(), _make_record(), _polylines_to_seq(), ndarray, Build V13 dataset: clean capitals (P, H, E, F, ...) & evenly spaced multi-… (+2 more)

### Community 57 - "RenderCliTests"
Cohesion: 0.20
Nodes (3): _fake_pages(), FakeBuilder, RenderCliTests

### Community 58 - "test_workflows.py"
Cohesion: 0.31
Nodes (4): expression(), plot_segments(), A bounded expression evaluator. Model-generated source code is never executed., TrustBoundaryTests

### Community 59 - "Jobs"
Cohesion: 0.28
Nodes (3): Jobs, Replace one allocated block, preserving every other stored stroke exactly., regenerate_block()

### Community 60 - "NaturalHandwriting Cross-Project Skill"
Cohesion: 0.25
Nodes (7): 1. List available profiles, 2. Quick text note (PNG + PDF), 3. Structured multi-block document (`--spec` or `--stdin`), Executable Paths, NaturalHandwriting Cross-Project Skill, Quick Usage, Visual QA & Compatibility Rules

## Knowledge Gaps
- **87 isolated node(s):** `name`, `version`, `private`, `type`, `node` (+82 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PersonalStrokePen` connect `PersonalStrokePen` to `Builder`, `neural.py`, `build_vector_training_data.py`, `build_v14_HEXi_dataset.py`, `build_v8_numbers_symbols_dataset.py`, `build_v9_math_numbers_dataset.py`, `Service`, `decode_luhman_sequence`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._
- **Why does `Builder` connect `Builder` to `neural.py`, `PersonalStrokePen`, `render_handwriting.py`, `InvalidInput`, `test_workflows.py`, `Jobs`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Why does `Store` connect `Builder` to `references.py`, `neural.py`, `Service`, `render_handwriting.py`, `verify_model.py`, `RenderCliTests`, `test_workflows.py`, `Jobs`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `Builder` (e.g. with `EngineUnavailable` and `NeuralPen`) actually correct?**
  _`Builder` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 19 inferred relationships involving `PersonalStrokePen` (e.g. with `Builder` and `EngineUnavailable`) actually correct?**
  _`PersonalStrokePen` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Are the 9 inferred relationships involving `Store` (e.g. with `export_profile_for_colab()` and `Service`) actually correct?**
  _`Store` has 9 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `InvalidInput` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`InvalidInput` has 5 INFERRED edges - model-reasoned connections that need verification._