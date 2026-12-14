# Project Sync State

- **Repo / Remote:** `local`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-15`)
- **Branch:** `main`
- **Git Status:** `clean on main (pushed to origin)`
- **Next / Notes:** `Backed up V4 to .local/timothy_run/restore_v4/. Purified word_bank.jsonl via PARSeq (363/540 clean words + 42 verified 1-2 char math/letter samples = 405 clean entries; scripts/build_v5_clean_dataset.py). Trained V5 personal Luhman Writer on Colab T4 (2,500 steps, 45% clean words / 30% 2-word stitched / 25% real lines, val_loss=0.3467, step 2500 EMA checkpoint installed in Timothy Labeled). Added lazy-imported PARSeq closed-loop verifier (backend/ocr_verifier.py), batched parallel diffusion + style sweep + height-matched subword splitting (backend/personal_pen.py), and descender-aware short-word baseline + math alignment (backend/generation.py). Showcase verification: 117/122 PARSeq-verified, 121/122 visually exact (1 caveat: Konsekuensi -> Konsekuens on Grid). All 27 Python tests, 4 Vitest tests, npm run build, 4 Playwright tests, scripts/verify_model.py, and git diff --check pass.`
