# Project Sync State

- **Repo / Remote:** `local`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-15`)
- **Branch:** `main`
- **Git Status:** `clean on main (pushed to origin)`
- **Next / Notes:** `Backed up V6 to .local/timothy_run/restore_v6/. Built V7 numbers & w/W dataset (1,794 entries including 59 PARSeq-verified synthesized decimals/negatives; scripts/build_v7_numbers_w_dataset.py). Trained V7 on Colab T4 (2,400 steps, val_loss=0.3374, step 2400 EMA checkpoint installed in Timothy Labeled). Hardened mid-x-height dash stitching without shrinking digits (backend/personal_pen.py), plot tick size/numeric spacing (backend/generation.py), and numeric min_conf>=0.62, nar_sim>=0.85, and per-digit height neatness checks (backend/ocr_verifier.py). Showcase verification: 114/122 PARSeq-verified, 0 number fallbacks, 0 w-word fallbacks (v7_yaxis.png, v7_berwenang.png, v7_lined_top.png). All 32 Python tests, 4 Vitest tests, npm run build, 4 Playwright tests, scripts/verify_model.py, and git diff --check pass.`
