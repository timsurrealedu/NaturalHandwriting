# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-26 12:20 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (harden capital K, serifed I / all-caps stitching, lowercase p descender protection, and 1-line inter-number gaps; deployed to OCI)`
- **Next / Notes:** `Hardened four live handwriting defects seen on OCI Telegram bot output: (1) protected and 2D-touch-merged multi-stroke initial capitals (K, Y, B, D, P, R, H) in backend/generation.py Pass 2a/2e plus _cap_glyph_k_penalty and float_pen/c_ord[1] fixes in backend/ocr_verifier.py; (2) enforced clean_pass on single capitals and all-caps chunk splits, added _stitch_allcaps_letters (wider I-adjacent spacing) in backend/personal_pen.py, added _cap_glyph_i_penalty, sits_under_bot serif allowance, serif attachment in cap_cl, and K/I Non-AR checks; (3) widened Pass 2a descender slot tolerance with width-weighted centers and protected 2-stroke lowercase p stems from being shoved up into b (Up, dp, pre), plus _lower_p_penalty and p Non-AR checks; (4) tightened inter-number gap discipline to max 1 blank line across auto, compact, flow, and multi-paragraph text blocks. Updated skills/natural-handwriting/SKILL.md and unit tests (128/128 Python tests passing).`
