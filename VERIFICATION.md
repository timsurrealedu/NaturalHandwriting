# Verification, 2026-12-24

The workspace, Flexcil PDF vector stroke extraction (both content-stream `S` paths and `/InkList` annotations) & image reference import, humanizer engine, math-aware tables, multi-curve/shaded/bar plots, extended basic drawing shapes & hatching, headless LaTeX layout (`backend/math_layout.py` including `\tilde`), context-aware 2D layout & keep-with-next, Colab dataset export / `luhman_writer_v1` personal checkpoint fine-tuning & import, and the CPU-verified PyTorch neural model are tested and passing. Local Ollama chat is intentionally omitted (`Edit directly` and slash commands work offline). Personal style fine-tuning was updated to **V21** on Colab T4 (warm-started from V20 after replacing floating-`J` synthetic rows and adding properly baseline-aligned `J`/`Q`/`q`/`y` words), paired with root-cause layout/punctuation/verifier fixes (math symbol typographic vertical slots, prose outer punctuation peeling + internal apostrophe/comma splitting, sentence-level word x-height harmonization, descender bowl-top + per-cluster baseline alignment including descending capital `J` and single-char/math `g/j/p/q/y/J` baselines, post-harmonization initial-capital height scaling, and `Q`/`j`/floating-or-sunken-descender geometry gates). Both active profiles hold **96 personal symbol keys**, and the final V21 showcase PNG was visually inspected in `.local/timothy_run/final_showcase_v21/NaturalHandwriting-V21-Showcase.png` plus 5 tight zoom crops.

| Check | Result |
| --- | --- |
| Python workflow, math layout, OCR & alignment tests | **94 passed** (unittest): includes `tests/test_math_layout.py` (including `\tilde` accent and small baseline personal `,`), `tests/test_layout.py`, `tests/test_ocr_and_alignment.py` (including prose punctuation peeling / internal apostrophe & general internal comma splitting, sentence-level x-height harmonization, `Copywrite` baseline alignment, sunken `q` top lifting in `quizzes`, undersized initial `Q` scaling in `Quantum`, descending single-char `'y'`/`'J'` and multi-letter `'Justify'`/`'Jacobian'`, broken left-footed `Q` & dotless `j` gates), `tests/test_colab_export.py`, `tests/test_render_cli.py`, and `tests/test_workflows.py` |
| TypeScript ink tests | **4 passed** (`npm test` / Vitest): pressure outlines, saved timeline, paper placement, vector/transparent export and metadata escaping |
| Browser workflows | **4 passed** (previously verified; `backend/neural.py` unchanged) |
| Native Slate validation | Export passed the sibling Slate app's actual `docSchema` |
| PDF export validation | Parsed with pdf-lib; A4 dimensions and page count checked; rendered with PDF.js and visually inspected |
| Build | `npm run build` (`tsc --noEmit` + Vite production build) passed |
| Python model install | **Passed**: Python 3.11.15 in `.venv`, PyTorch `2.8.0+cpu`, TensorFlow `2.15.1`, OpenCV `4.11.0.86`, FastAPI `0.135.1`; `model_weights.h5` and `mobilenet_v2.h5` downloaded and checksum-verified in `~/.local/share/NaturalHandwriting/models` |
| Neural numerical parity | **Passed**: `scripts/verify_model.py` passed (`maxAbsError <= 1.55e-5`); `backend/neural.py` untouched (`git diff backend/neural.py` empty) |
| Local chat/vision | Skipped intentionally: `ollama` and `qwen3-vl:4b` not installed (`Edit directly` and `/text`, `/math`, `/plot`, `/table`, `/tree`, `/diagram` commands work offline) |
| Personal Flexcil vector fine-tune (V21) | **Passed (V21 Deployed + 96 Personal Symbol Keys)**: Dropped 16 old floating-`J` synthetic rows (`v20_qj_Jz_*`) and synthesized `113` clean `J`/`Q`/`q`/`y` words using `_stitch_v21_word` (capital `J` 68% above / 32% below baseline, tall round `Q`, level descending `g/j/p/q/y`) exclusively from `v19_glyph_` pools -> `word_bank_v21.jsonl` (`5,670` entries, `79` new V21 train rows) + `val_v21_jqy.jsonl` (`34` entries). Trained `1,250` steps on Colab T4 (`scripts/train_personal_writer_v21.py`, warm-started from V20, backup at `.local/timothy_run/restore_v20/personal_stroke_denoiser.pt`). Monotonic improvement with `ok=True` on all 10 splits (`v21`: `0.2535 -> 0.2424`, `v20`: `0.2256 -> 0.2216`, `v19`: `0.2037 -> 0.2023`, `v18`: `0.2173 -> 0.2152`, `v17`: `0.2070 -> 0.2068`, `v16`: `0.2497 -> 0.2494`, `v15`: `0.2569 -> 0.2549`, `h`: `0.2322 -> 0.2320`, `w`: `0.2276 -> 0.2289`, `m`: `0.1839 -> 0.1837`, `comp`: `0.2293 -> 0.2256`, delta `-0.0037`). Deployed to all 5 active checkpoint paths; visually inspected `qa_v21_colab.png` and final `NaturalHandwriting-V21-Showcase.png` (`546` strokes, 1 page, 2 warnings) + 5 tight zoom crops (`Justify`, `why`, `Jacobian`, `Output`, `∃y`, `{y}`, `Jika`, `fungsinya`, `Pengujian`, `Quick`, `jazz`, `quizzes!`, `3,14`, `-9,04?"`, `2.468,50`). |
| Personal Flexcil vector fine-tune (V20) | Superseded by V21 (backup retained at `.local/timothy_run/restore_v20/personal_stroke_denoiser.pt`). Harvested Page 3 `?`/`'`/`"` (`96` total keys), purged 26 broken/old `Q` rows, trained 2,000 steps on Colab T4 (`composite`: `0.2361 -> 0.2211`). |
| Personal Flexcil vector fine-tune (V19) | Superseded by V20 (backup retained at `.local/timothy_run/restore_v19/personal_stroke_denoiser.pt`). Parsed 3,913 `/InkList` vector strokes across 7 pages of `Copywrite-TimmyWrote.pdf` (`composite`: `0.2334 -> 0.2177`, 80 freshly harvested symbols). |
| Personal Flexcil vector fine-tune (V18) | Superseded by V19/V20 (backup retained at `.local/timothy_run/restore_v18/personal_stroke_denoiser.pt`). Built `4,887`-entry V18 dataset (`composite`: `0.2436 -> 0.2309`). |

Screenshots and example exports are development artifacts in `.local/verification`, excluded from the distributable. All test references are explicitly synthetic. The Windows/Linux model setup scripts have been syntax reviewed; a successful online installation is still required to validate them end to end.

## Known issues

- None currently tracked for core digit generation (`5` top horizontal bar and `7` middle crossbar resolved in V12).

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
