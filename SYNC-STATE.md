# Project Sync State

- **Repo / Remote:** `local`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-15`)
- **Branch:** `main`
- **Git Status:** `clean on main (pushed to origin)`
- **Next / Notes:** `Added freehand C1 spline graph synthesis (sketchy_axis, sample_axis, sketchy_tick, sketchy_curve, pressure_variation, y-tick label coverage) in backend/marks.py and backend/generation.py. Hardened equation/number/symbol synthesis: adjacent collision & 2-char/upright-J neatness gates + 2-char non-AR check (backend/ocr_verifier.py), clean_pass preference and 2-char/decimal splitting (backend/personal_pen.py), and Pass 2d-b inter-character clearance + uniform Builder.glyph scaling + centered equation tokens (backend/generation.py). Verified with 41 Python tests, 4 Vitest tests, npm run build, 4 Playwright tests, git diff --check, and QA PNGs.`
