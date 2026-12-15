# Project Sync State

- **Repo / Remote:** `local`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-15`)
- **Branch:** `main`
- **Git Status:** `clean on main (pushed to origin)`
- **Next / Notes:** `Backed up V7 to .local/timothy_run/restore_v7/. Fixed KaTeX .sqrt vinculum bounds (src/math.ts), refined constructed symbol paths and aspect-preserving personal_paths (backend/marks.py), added continuous paired sqrt+vinculum rendering, Pass 2d digit-height harmonization/dot-snapping/bar-clamping, numeric size weighting, and table header spacing (backend/generation.py), plus stricter V8 AR+NAR/neatness gates (backend/ocr_verifier.py). Built 2,824-entry V8 dataset with 8 aspect-true personal arrows (scripts/build_v8_numbers_symbols_dataset.py) and warm-started V8 on Colab T4 for 2,600 steps (scripts/train_personal_writer_v8.py; installed in Timothy Labeled). V8 5-problem UAS showcase (3 pages, 1,048 strokes, 509.9s) hit 238/253 (94.1%) PARSeq-verified with crisp √‾LC‾, →, Greek symbols, 3.82, 38.2, 0.55, 5.10, VA, R, and 400/600; 37 Python tests, 4 Vitest tests, npm run build, 4 Playwright tests, scripts/verify_model.py, and git diff --check pass.`
