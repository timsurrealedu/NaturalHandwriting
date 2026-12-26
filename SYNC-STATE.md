# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-26 13:02 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (fix Dynamic/Dyn initial-cap merge & _estimate_xh, fill lined pages down to y=1082 before breaking, add mandatory assignment header rule; deployed to OCI)`
- **Next / Notes:** `Fixed three live OCI Telegram bot issues: (1) tightened Pass 2e initial-capital 2D-touch merge in backend/generation.py (requires len(w_cl) > n_alpha_word, core_w touch radius/stem width, descender guard, lowercase guard) so complete capitals like D in Dynamic never swallow y/n, plus _estimate_xh returning 0.0 for tall-only merged subwords in backend/personal_pen.py; (2) added _lined_last_rule_y() and ensure_line_space() in backend/generation.py so lined pages fill all ruled lines down to y=1082 before page-breaking (fixing 2 wasted blank lines on Page 1 pseudocode); (3) added mandatory top-line assignment header ("2902578396 Timothy Sebastian Darmawan" in blocks[0]) to bot/drafter.py and skills/natural-handwriting/SKILL.md. Verified 135/135 Python tests, synced SkillGate, and deployed to OCI.`
