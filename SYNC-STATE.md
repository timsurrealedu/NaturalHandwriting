# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-25 20:45 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (OCI private Telegram bot package, timmy-voice Gemini drafter, warm Colab T4 manager, systemd unit, and CLI --no-local-fallback)`
- **Next / Notes:** `Added bot/ (ingest.py for .pptx/.pdf/image/text, drafter.py with baked-in timmy-voice laws + deterministic prose sanitizer + Gemini Free Tier REST client + 1-retry validation repair, colab_manager.py with serialized warm session reuse + dead-session retry + auth error detection + 30m idle auto-stop, telegram_bot.py with strict chat_id allowlist + draft/revise/render/slate inline workflow), deploy/oci/ (requirements-bot.txt, nh-bot.service reading /etc/oci-homelab/telegram.env + nh-bot.env, install_oci.sh), and --no-local-fallback + models/profiles checkpoint detection in scripts/render_handwriting.py. Verified: 118/118 Python tests, 4/4 Vitest, tsc/Vite build, backend/neural.py untouched, git diff --check clean.`
