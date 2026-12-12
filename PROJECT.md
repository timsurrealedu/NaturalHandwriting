# Project memory

NaturalHandwriting is a standalone local React/TypeScript/Vite notebook app with a Python service. Windows/Linux PC runs the models; a paired tablet browser can use the PC over LAN. User wants photo-conditioned variable handwriting, English/Indonesian, math, technical drawings, and Slate-compatible paper and editable ink. Image samples alone must work; digital strokes are optional.

- `src/App.tsx`, `DraftEditor.tsx`: profiles, randomness & layout settings, Colab dataset export / `.pt` import, reference gallery, reviewed composition (`text`, `heading`, `math`, `plot`, `table`, `tree`, `diagram`), async job polling, saved notebooks, exports, model status, pairing.
- `src/ReferenceEditor.tsx`, `src/pdfImport.ts`: image & Flexcil PDF import (page picker, vector-path hinting, batch line slicing), crop/rotate/deskew, grayscale preprocessing, optional digital pen timing/pressure, manual or local vision labeling.
- `src/math.ts`: KaTeX measures semantic formula layout; output uses strokes, not font outlines.
- `src/ink.ts`, `NotebookPreview.tsx`, `exports.ts`: Slate direct pressure outlines, playback, paper, SVG/PNG/vector PDF.
- `backend/service.py`, `server.py`: shared FastAPI/stdlib adapter, same-origin auth, LAN pairing, Colab bundle/checkpoint endpoints, API/static serving.
- `backend/references.py`, `storage.py`, `backups.py`, `colab_export.py`: local reference preparation, batch line slicing, slant/drift/tremor style extraction, profiles, atomic JSON storage, checksum ZIP backups, Colab dual-input dataset exporter.
- `backend/neural.py`, `personal_pen.py`: verified PyTorch port of pinned Luhman checkpoint and original Keras MobileNetV2 (`mobl*` + `block_*` H5 layers), plus optional loader for Colab-trained `personal_stroke_denoiser.pt`. Imports ML packages lazily.
- `backend/composer.py`: direct slash-commands (`/text`, `/math`, `/plot`, `/table`, `/tree`, `/diagram`) and optional localhost Ollama `qwen3-vl:4b`.
- `backend/generation.py`: per-block seeds, neural text with multi-crop blending & phrase humanization, open tables, top-down/left-right trees, plots, extended diagrams, pagination, cancellation, exact preservation of other blocks when regenerating one, atomic save and prior revisions.
- `backend/marks.py`, `plots.py`, `schema.py`: multi-octave stroke humanizer (tremor, bow, overshoot, pressure taper), sampled personal symbols, provisional math marks, geometric drawings, bounded AST function evaluation, input validation.
- `scripts/setup.ps1`/`.sh`: Python 3.11, CUDA 12.6 or CPU torch, model downloads, mandatory upstream numerical comparison. `launch` scripts support optional LAN.

Slate lives at `../Slate`. No sibling files are changed. Native `.slate-notebook` is the full SlateDocument JSON, without wrappers or NaturalHandwriting metadata. A4 is 794×1123 logical pixels. Lined paper starts at y=74 and x=52; grid defaults to 24 px. Pressure renderer matches Slate direct strokes.

Current test evidence is recorded in `VERIFICATION.md`. On Arch Linux, Python 3.11, CPU PyTorch, TensorFlow parity verification (`scripts/verify_model.py`), `dist/` build, Vitest, Python workflow tests, and Playwright browser tests all pass; Ollama chat was intentionally skipped, and personal style fidelity awaits user photos / Flexcil PDFs and Colab Pro fine-tuning. Do not claim personal style fidelity or bypass the Luhman numerical gate. Never replace unavailable neural text with a handwritten font.

Data uses machine-local app storage or `NATURAL_HANDWRITING_DATA`; development/tests override it into `.local`. Releases exclude runtime profiles, model weights, environments, and generated verification outputs. Bundled test fixtures are explicitly synthetic. Fonts and browser assets are bundled for offline use.

Parent workspace is Syncthing-backed. Do not switch branches in place or modify Slate to implement this app. Dependencies were copied read-only from Slate for restricted development, preserving package-local version differences; users install normally. No subagents unless explicitly requested by the user or applicable instructions.
