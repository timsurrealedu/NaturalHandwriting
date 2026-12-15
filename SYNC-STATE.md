# Project Sync State

- **Repo / Remote:** `local`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-16`)
- **Branch:** `main`
- **Git Status:** `clean on main (pushed to origin)`
- **Next / Notes:** `V11 multi-digit spacing & anti-warping hardening complete: airy 3,423-entry V11 dataset (982 >=3-char numbers + 42 val_math_v11, scripts/build_v11_spaced_numbers_dataset.py), 2,400-step T4 fine-tune warm-started from V10 (scripts/train_personal_writer_v11.py; val_math 0.1942->0.1754, comp 0.2373->0.2262), digit-aware _numeric_step_length (backend/personal_pen.py), gentler Pass 2b + airy Pass 2d-b digit/dot/minus clearance (backend/generation.py), and 0.13*h collision / 0.88*h fused-blob gates (backend/ocr_verifier.py). Verified with 48 Python tests, 4 Vitest tests, npm run build, 4 Playwright tests, verify_model.py, V11 multi-digit E2E QA (60/60 = 100.0% R1/R2, 0 fallbacks), and git diff --check. Known issue for next session: multi-digit '5' (e.g. 7542) still occasionally drops its top horizontal bar; extend barless-5 detection in backend/ocr_verifier.py to multi-digit numbers and reinforce clean-roof 5s in training.`
