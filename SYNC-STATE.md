# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-25 20:35 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (Colab T4 FP16 autocast, device pinning, pre-flight validator, operator splitting, streaming warm-session wrapper, fast mode, and SKILL.md sync)`
- **Next / Notes:** `Fixed all 5 rendering bottlenecks/bugs: (1) FP16 autocast on Tesla T4 in backend/personal_pen.py; (2) pin_to_device/release_device across Builder.build() and write_words_batch(); (3) REPO_ROOT-anchored _default_hub_dir() with NH_TORCH_HUB_DIR override in backend/ocr_verifier.py, shared split_word_punct_pieces() for 2-char operators (==, <=, >=, !=, ->, <-) and validate_spec_for_render() pre-flight validator in backend/generation.py; (4) Popen stderr streaming + 30s heartbeat, warm --colab-session bundle-hash reuse with spec-only upload, persistent /content/.local PARSeq cache, --upgrade-strategy only-if-needed, and --colab-timeout default 1800 in scripts/render_handwriting.py; (5) CUDA batch size 16, document-wide prefetch, 3-variant short-token cache, prose Round 2b caps, and --fast / --validate-only CLI flags. Updated skills/natural-handwriting/SKILL.md with timmy-voice rule and Fast & Safe Multi-Document Workflow, synced to SkillGate (identical). Verified: 110/110 Python tests, 4/4 Vitest, tsc/Vite build, backend/neural.py untouched, git diff --check clean.`
