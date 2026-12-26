# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-27 00:40 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (feat: V23 handwriting hardening for capital M/A/Y, lowercase m/j/y/l, doubled-char spelling, and hyphen spacing)`
- **Next / Notes:** `Built and trained clean whole-alphabet V23 checkpoint (sha256: 81255c26fad0b969c8d44e73839023faa71e2c65cfd2362823bd438189fd25fe; 1250 steps on Colab T4, comp val 0.2379 -> 0.2290) and installed into local Timothy profiles + oci-nh. Hardened backend/ocr_verifier.py (_cap_max_aspect, grounded M, Y, m, elevated/randomized j dots with anti-stealing, _estimate_x_band replacing fixed 0.72*core_h cutoff, descender depth>=0.34x/h>=1.30x with overlapping stroke isolation, ascender h>=1.35x, single t/f crossbar bleed guard), backend/personal_pen.py (unified prose neatness >= -1.35, doubled-char step bump & split protection, _stitch_allcaps_letters aspect cap), and backend/generation.py (all-caps scale_x 1.04 clamped [0.92,1.08], Pass 2e aspect cap, _cl_body_box, Pass 2a [0.11,0.14] descender dead-zone fix, crossbar clamp, hyphen/operator gaps 0.16/0.11/0.13). Verified 147/147 Python tests, git diff --check clean, Colab T4 visual preview approved, SkillGate synced, and oci-nh deployed (nh-batch terminated).`
