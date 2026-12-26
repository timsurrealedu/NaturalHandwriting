# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-26 12:35 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (add Antigravity CLI agy -p drafter backend for Google AI Pro / Gemini Helium with auto fallback to Gemini REST; deployed to OCI)`
- **Next / Notes:** `Added optional agy -p drafter backend (bot/drafter.py, bot/telegram_bot.py, deploy/oci/nh-bot.service, README.md) defaulting to NH_DRAFT_BACKEND=auto and NH_AGY_MODEL=gemini-helium-high. Supports multimodal attachment read_file inspection, JSON envelope parsing, typed AgyAuthError/RateLimitError handling, conversation_id persistence/resume across revisions (state/agy_conv.txt, cleared on /new and /cancel), and seamless fallback to Gemini REST until one-time agy login --no-browser is completed on OCI.`
