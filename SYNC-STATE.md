# Project Sync State

- **Repo / Remote:** `https://github.com/timsurrealedu/NaturalHandwriting.git`
- **Primary OS:** `Either`
- **Last Edited On:** `Arch` (`2026-12-26 15:23 +07:00`)
- **Branch:** `main`
- **Git Status:** `pushed (perf: avoid emulated bf16 on T4, add batched Round 2, and cap redundant fallbacks)`
- **Next / Notes:** `Fixed Tesla T4 (sm_75) 14x PARSeq / 3.5x pen slowdown caused by PyTorch 2.14 torch.cuda.is_bf16_supported() defaulting to software-emulated bf16: added _cuda_native_bf16() in backend/ocr_verifier.py (PARSeq uses native fp16 on T4, bf16 on sm_80+; pen uses native fp32 on T4 to avoid neural.py -1e12 fp16 mask overflow without touching neural.py parity hash). Added batched Round 2 + progress callbacks in backend/personal_pen.py, single-shot/CUDA-batched _try_allcaps_stitch, deduplicated Round 3 splits, _depth==0 Round 4 guard, fast_mode redundant split pruning, and prefetch progress streaming in backend/generation.py. Verified 140/140 Python tests and git diff --check; deployed to OCI (live Colab T4 timing re-check pending after urgent push).`
