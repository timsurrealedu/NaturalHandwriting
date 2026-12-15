# Verification, 2026-12-15

The workspace, Flexcil PDF vector stroke extraction & image reference import, humanizer engine, open tables, top-down trees, technical drawing paths, Colab dataset export / `luhman_writer_v1` personal checkpoint fine-tuning & import, and the CPU-verified PyTorch neural model are tested and passing. Local Ollama chat is intentionally omitted (`Edit directly` and slash commands work offline). Personal style fine-tuning was run on Colab L4 using 368 calibrated vector stroke sequences extracted from Timothy's 8 unique Flexcil PDFs (`scripts/extract_flexcil_strokes.py`, `scripts/build_vector_training_data.py`, `scripts/train_personal_writer.py`), with end-to-end Grid and Lined showcase notebooks (PNG + vector PDF) rendered and visually inspected in `.local/timothy_run/final_showcase/`.

| Check | Result |
| --- | --- |
| Python workflow, OCR & alignment tests | **48 passed**: reference storage, batch PDF/page line slicing, vector hints, archived checksums/traversal & `dynamics`/`layoutStyle` round-trip, recorded pressure/timing, invalid-sample atomicity, organic humanizer non-collinearity & seeded determinism, open tables & top-down trees, Slate structure, selected-block preservation, cancellation, symbols, arrows in either direction, lined baselines, exact source text, numeric validation, auth/pairing, model readiness, Colab ZIP bundle export, PARSeq `match_target` typo/case/digit/single-char rejection, `_split_point` & `_stitch_subwords` alignment/height-matching/dash-centering, `stroke_neatness_score` (numeric digit-component ratio, flying-bar, `2/4/5/7` structural sanity, `1/4/8/9` balance, slant-deadband, & airy vs tight/fused multi-digit checks), `render_digit_in_context` (`2-X-5` single-digit OCR), Pass 2a/2b alignment (including gentler `0.45->0.28` numeric threshold), Pass 2d per-digit height harmonization, dot anchoring, deadband-preserving slant damping & `0.16->0.19`/`0.10->0.13` airy digit/dot/minus clearance, `_numeric_step_length`, continuous paired `√`+vinculum rendering, aspect-preserving `personal_paths`, equation punctuation routing, and multi-char math `write_run` |
| TypeScript ink tests | **4 passed**: pressure outlines, saved timeline, paper placement, vector/transparent export and metadata escaping |
| Browser workflows | **4 passed**: desktop image upload/crop, graph + arrow generation, playback, block regeneration, all exports, saved reopening; mobile digital capture and recorded symbol generation; formula measurement, keyboard dialogs, dark theme and reduced motion; multi-page Flexcil PDF import, batch line slicing, Colab bundle ZIP export, and Table/Tree editors |
| Native Slate validation | Export passed the sibling Slate app's actual `docSchema` |
| PDF export validation | Parsed with pdf-lib; A4 dimensions and page count checked; rendered with PDF.js and visually inspected |
| Build | `npm run build` (`tsc --noEmit` + Vite production build) passed |
| Python model install | **Passed**: Python 3.11.15 in `.venv`, PyTorch `2.8.0+cpu`, TensorFlow `2.15.1`, OpenCV `4.11.0.86`, FastAPI `0.135.1`; `model_weights.h5` and `mobilenet_v2.h5` downloaded and checksum-verified in `~/.local/share/NaturalHandwriting/models` |
| Neural numerical parity | **Passed**: `scripts/verify_model.py` passed across all 3 encoder widths (`96`, `384`, `960`), writer sequence lengths (`104`, `256`), pen lifts, attention, and 3 reverse diffusion steps (`maxAbsError <= 1.55e-5`, within `rtol=2e-4`, `atol=2e-4`/`5e-4`). End-to-end `Builder` smoke check generated 1 page / 29 strokes (`text` + `table` + `tree`, 0 warnings) |
| Local chat/vision | Skipped intentionally: `ollama` and `qwen3-vl:4b` not installed (`Edit directly` and `/text`, `/math`, `/plot`, `/table`, `/tree`, `/diagram` commands work offline) |
| Personal Flexcil vector fine-tune | **Passed (V11)**: Backed up V10 (`restore_v10/`), built an airy `3,423`-entry V11 dataset (`982` `>=3`-char multi-digit numbers + `42`-entry `val_math_v11.jsonl`, `scripts/build_v11_spaced_numbers_dataset.py`; digit-digit gaps `1.05..1.50`, dot gaps `0.65..0.95`, minus gaps `0.85..1.20`), and warm-started 2,400 steps on Colab T4 from V10 (`scripts/train_personal_writer_v11.py`; `val_math: 0.1942 -> 0.1754`, `comp: 0.2373 -> 0.2262` at step 2250 `v11_best.pt`). Added digit-aware `_numeric_step_length` (`backend/personal_pen.py`), airy Pass 2b/2d-b spacing & minus clearance (`backend/generation.py`), and `0.13*h` collision / `0.88*h` fused-blob gates (`backend/ocr_verifier.py`). V11 multi-digit E2E QA (`qa_v11_multidigit_e2e.png`, `60` samples across `7542, 480, 2.57, -0.459, 4.75, 1489, 2457, 0.457, 219.3, 18.67, 0.0387, 240, 360, 600, 3.1416`) passed **`60/60` (`100.0%`)** in R1/R2 (`51` R1, `9` R2, `0` splits, `0` fallbacks); V9 5-problem UAS showcase previously verified `240/255` (`94.12%`, `0` pure-number failures; 13 constructed math symbols remain flagged provisional) |

Screenshots and example exports are development artifacts in `.local/verification`, excluded from the distributable. All test references are explicitly synthetic. The Windows/Linux model setup scripts have been syntax reviewed; a successful online installation is still required to validate them end to end.

## Known issues

- **Multi-digit `5` missing top horizontal bar (e.g., `7542`):** Digit `5` inside multi-digit numbers still occasionally drops its top horizontal bar (rendering an `S`-like body) because the 2-stroke roof can drop mid-sequence and the barless-`5` check in `backend/ocr_verifier.py` currently only checks single-digit `'5'`. Next session: extend barless-`5` detection to multi-digit numbers and reinforce clean-roof `5`s in training.

## Model gate

`scripts/verify_model.py` compares the pinned, unmodified upstream TensorFlow model against the PyTorch implementation on CPU. It checks three image widths, masked attention and two stroke sequence lengths, pen lifts, noise predictions, and three reverse diffusion steps using identical noise inputs. Tolerances are `rtol=2e-4`, `atol=2e-4` for forward passes and `atol=5e-4` for diffusion steps. Any failure exits without issuing a passing report.

`backend/neural.py` requires a report matching the inference source hash, model revision, and both asset hashes before declaring readiness or loading the pen for generation. This gate has been tested with absent, corrupt, and unverified model assets. Passing numeric parity checks conversion correctness; it does not establish personal handwriting fidelity. That requires real sample pages and output review.

## Interface review (2026-10-04)

Reading this as an Operate surface for personal notebook writing, using Slate's quiet workspace conventions. Dials: design variance 4, motion 3, visual density 6. Native CSS and controls reuse Slate's DM Sans, Source Serif paper empty state, restrained accent, and paper geometry.

| Before | After | Why |
| --- | --- | --- |
| A completed job could leave the blank preview visible | Fetch the saved notebook before switching the job to its terminal state | Keeps polling cleanup from discarding the completed result |
| Dialog focus could start at Close or disappear after dismissal | Focus the named input on opening, close before unmount, restore the trigger | Preserves keyboard navigation |
| Dot circles touched the pattern tile's edge | Center dots within phased tiles, matching Slate's implementation | Keeps full circular dots and consistent spacing in preview/export |
| Lined text could start between rules after a previous block | Snap text baselines and heading spacing to the paper rules | Aligns generated ink with the requested paper |
| Selected-block regeneration remeasured all saved formulas | Reuse the saved semantic layout | Preserves other blocks across browser font/rendering differences |
| Long or narrow reference lines could be stretched | Preserve proportions and sample long lines in separate crops | Retains the source letter shape for model conditioning (verified 2026-12-01) |

Core and Operate preflight:

- [x] Mode, brief, dials, and the reused Slate conventions declared.
- [x] Redesign audit: N/A, new project. Existing Slate conventions inspected read-only.
- [x] No em dashes in interface copy; scanner reports none.
- [x] Theme, single accent, and radius conventions consistent; the paper retains its own saved color in dark mode.
- [x] Contrast checked: light muted text 5.74:1; light primary labels 7.35:1; dark muted text 7.36:1; dark primary labels 7.68:1.
- [x] UI typography and one-line desktop actions inspected; serif is confined to the Slate-inspired paper empty state. Italic display clearance: N/A, no italic display copy.
- [x] Visible copy reviewed, including singular reference counts and model readiness.
- [x] Motion limited to feedback and explicitly requested handwriting playback; no automatic playback or scroll effects. Reduced motion removes UI transitions and pressed transforms.
- [x] Light/dark tokens and backgrounds inspected; dark theme exercised in the browser test.
- [x] Mobile controls collapse structurally into controls/preview views, using dynamic viewport height. Overflow checked at 393 px width.
- [x] Native labeled forms, focus rings, disabled/busy controls, inline alerts, progress, success and empty states exercised. Modal focus and dismissal tested.
- [x] Spacing/dividers group controls; no decorative dashboard cards or status dots.
- [x] Preview is actual paper and actual generated strokes. Decorative imagery: N/A. Functional geometry and the simple app mark use SVG.
- [x] Counts, timing, revision, graph ranges, and progress come from stored or computed state. Test names/data are fixtures.
- [x] Copy, palette, and layout reviewed against the anti-slop guidance.
- [x] No external frontend assets or requests during the desktop workflow. PDF code loads on export; complete Core Web Vitals benchmarks are not claimed.
- [x] Operate typography, semantic color states, standard controls, overlays, responsive structure, and restrained motion checked; layer conventions are documented in `styles.css`.
