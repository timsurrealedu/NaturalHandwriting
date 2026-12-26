# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-26 13:49 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (fix(bot): enforce Colab timeouts with auto-recycle, cancel button, status queries, and revise button feedback)`
- **Next / Notes:** `Fixed 3 live OCI Telegram bot issues: (1) added hard Python subprocess timeouts in scripts/render_handwriting.py (45s warm probe, 180s create/upload/download, colab_timeout+60s render) and lowered default colab_timeout to 600s in bot/colab_manager.py with timeout dead-session auto-recycle, non-blocking process-group cancel_render(), and deadlock-free stop_session(); (2) intercepted short EN/ID render status queries ("is it done yet?", "udah selesai?", "masih lama?") during active renders with elapsed time + Cancel Render button, plus /status and /cancel render support; (3) guarded answerCallbackQuery against expired HTTP 400 errors, added immediate chat status messages, dynamic 0.65x/1.35x word targets, and before->after word counts on Shorter/More Detail buttons. Verified 138/138 Python tests (venv), synced SkillGate, deployed to OCI, and stopped wedged nh-oci session.`
