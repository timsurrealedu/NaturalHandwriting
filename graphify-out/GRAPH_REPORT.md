# Graph Report - NaturalHandwriting  (2026-12-13)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 423 nodes · 889 edges · 25 communities (20 shown, 5 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 38 edges (avg confidence: 0.63)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 17
- Community 18

## God Nodes (most connected - your core abstractions)
1. `InvalidInput` - 44 edges
2. `Builder` - 31 edges
3. `WorkflowTests` - 25 edges
4. `page_spec()` - 22 edges
5. `Store` - 20 edges
6. `Service` - 16 edges
7. `text()` - 15 edges
8. `Jobs` - 14 edges
9. `App()` - 14 edges
10. `compilerOptions` - 13 edges

## Surprising Connections (you probably didn't know these)
- `WorkflowTests` --uses--> `InvalidInput`  [INFERRED]
  tests/test_workflows.py → backend/schema.py
- `WorkflowTests` --uses--> `Store`  [INFERRED]
  tests/test_workflows.py → backend/storage.py
- `TrustBoundaryTests` --uses--> `Service`  [INFERRED]
  tests/test_workflows.py → backend/service.py
- `WorkflowTests` --uses--> `Jobs`  [INFERRED]
  tests/test_workflows.py → backend/generation.py
- `WorkflowTests` --uses--> `Service`  [INFERRED]
  tests/test_workflows.py → backend/service.py

## Import Cycles
- None detected.

## Communities (25 total, 5 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.07
Nodes (53): api(), download(), fileData(), saveBlob(), App(), compose(), createProfile(), exportPage() (+45 more)

### Community 1 - "Community 1"
Cohesion: 0.08
Nodes (48): Any, import_profile(), export_profile_for_colab(), extract_hand_perturbation_profile(), Export dual-input (live strokes + scanned lines) NaturalHandwriting profiles…, Convert recorded absolute [{x, y, p, t}, ...] strokes into [dx, dy, pen_lift,…, Estimate personal hand speed, pressure variance, and micro-tremor from recorded…, Export both recorded stroke sequences and cropped scanned line images into a… (+40 more)

### Community 2 - "Community 2"
Cohesion: 0.04
Nodes (44): @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, dependencies, @fontsource/source-serif-4, @fontsource-variable/dm-sans, katex, pdf-lib (+36 more)

### Community 3 - "Community 3"
Cohesion: 0.10
Nodes (16): Layer, Model, AffineTransformLayer, ConvSubLayer, create_padding_mask(), DecoderLayer, DiffusionWriter, ff_network() (+8 more)

### Community 4 - "Community 4"
Cohesion: 0.13
Nodes (4): Builder, slate_document(), graph_spec(), WorkflowTests

### Community 5 - "Community 5"
Cohesion: 0.10
Nodes (30): Semantic page layout followed by personalized, seeded stroke synthesis., Local handwriting, reference learning, and notebook service., available(), build_writer(), EngineUnavailable, find_array(), h5_arrays(), InvalidText (+22 more)

### Community 6 - "Community 6"
Cohesion: 0.13
Nodes (21): applyTransform(), clipToBox(), DrawOPS, LoadedPdf, loadPdfDocument(), extractVectorHints(), PdfRenderResult, sampleCubic() (+13 more)

### Community 7 - "Community 7"
Cohesion: 0.12
Nodes (11): Jobs, Replace one allocated block, preserving every other stored stroke exactly., regenerate_block(), authorized(), fastapi_app(), handle(), local_peer(), main() (+3 more)

### Community 8 - "Community 8"
Cohesion: 0.10
Nodes (19): DOM, DOM.Iterable, ES2022, src, vite/client, compilerOptions, allowImportingTsExtensions, esModuleInterop (+11 more)

### Community 9 - "Community 9"
Cohesion: 0.18
Nodes (12): arc(), humanize_neural_paths(), line(), polyline(), Geometric stroke constructions and sampled personal symbol trajectories., Apply subtle organic baseline tilt, drift, slant jitter, and scale variation to…, Organic hand-drawn closed ellipse with slight radius asymmetry and overlap/gap., Hand-drawn polygon edges with per-corner jitter and optional slight line… (+4 more)

### Community 11 - "Community 11"
Cohesion: 0.33
Nodes (4): manifest, seen, source, target

### Community 13 - "Community 13"
Cohesion: 0.50
Nodes (3): setup.sh script, UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR

### Community 14 - "Community 14"
Cohesion: 0.67
Nodes (3): TreePreview(), layout(), measure()

## Knowledge Gaps
- **60 isolated node(s):** `Tab`, `PaperStyle`, `Reference`, `Box`, `PdfRenderResult` (+55 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `InvalidInput` connect `Community 1` to `Community 4`, `Community 5`, `Community 7`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Why does `Builder` connect `Community 4` to `Community 1`, `Community 5`, `Community 7`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Why does `WorkflowTests` connect `Community 4` to `Community 1`, `Community 7`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `InvalidInput` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`InvalidInput` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `Builder` (e.g. with `EngineUnavailable` and `NeuralPen`) actually correct?**
  _`Builder` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `WorkflowTests` (e.g. with `Builder` and `Jobs`) actually correct?**
  _`WorkflowTests` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `Store` (e.g. with `export_profile_for_colab()` and `Service`) actually correct?**
  _`Store` has 5 INFERRED edges - model-reasoned connections that need verification._