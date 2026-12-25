# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-25 22:50 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (fix Colab stdout polluting --json, fix PPTX grouped/OMML/SmartArt extraction, template logo dedup, and anti-hallucination grounding; deployed to OCI)`
- **Next / Notes:** `Fixed two live Telegram bot bugs: (1) redirected colab new/upload/exec/download stdout to stderr in scripts/render_handwriting.py plus added defensive trailing-JSON parsing in bot/colab_manager.py so --json stdout is never corrupted by Colab logs; (2) upgraded bot/ingest.py to recursively traverse grouped shapes, extract XML/OMML math and SmartArt text, deduplicate repeated template logos (>=3 slides) and prioritize exercise-slide images with slide labels, and added strict anti-hallucination grounding (removing the Climbing Stairs DP example) in bot/drafter.py. Verified 126/126 Python tests and deployed to OCI.`
