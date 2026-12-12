# NaturalHandwriting — Colab Pro Upgrade Walkthrough

Upgraded the existing `NaturalHandwriting` app with a dual-input (**live recorded strokes + scanned paper crops**) dataset exporter and Google Colab Pro fine-tuning notebooks for personalized, non-deterministic handwriting synthesis.

## What Was Added

- **Dual-Input Colab Exporter & Hand Dynamics (`backend/colab_export.py`):**
  - `strokes_to_relative_steps` converts recorded absolute `[{x, y, p, t}, ...]` stroke data from `Store` profiles into `[dx, dy, pen_lift, pressure, dt]` trajectories with upward-positive `dy`.
  - `extract_hand_perturbation_profile` measures `mean_pressure`, `pressure_std`, `median_speed`, and `micro_tremor_rad` from recorded trajectories to inform natural human jitter on geometric drawings and graphs.
  - `export_profile_for_colab` exports both `strokes_dataset.jsonl` (recorded trajectories) and `image_lines_dataset.jsonl` + cropped `images/*.png` line bands (from `preview.png` and `bands`), along with `manifest.json`.
- **Colab Pro Training Notebooks (`colab/`):**
  - `colab/README.md` — Workflow instructions from local profile collection to Drive upload and Colab Pro GPU runs.
  - `colab/01_finetune_stroke_diffusion.ipynb` — Conditional DDPM transformer denoiser over `[dx, dy, pen_lift]` sequences from `strokes_dataset.jsonl` (Colab Pro L4/A100).
  - `colab/02_finetune_diffusionpen_scans.ipynb` — Few-shot `DiffusionPen` adaptation scaffold over cropped scanned line images (`image_lines_dataset.jsonl`).
- **Tests (`tests/test_colab_export.py`):**
  - Verifies relative stroke coordinate conversion, hand dynamics extraction, and end-to-end dual-input export (`strokes_dataset.jsonl`, `image_lines_dataset.jsonl`, and cropped PNG assets).

## How to Use

1. Collect personal handwriting references in the local app (**Record sample** for live strokes + **Add images** for scanned paper lines/symbols/drawings).
2. Export your profile bundle:
   ```python
   from backend.storage import Store
   from backend.colab_export import export_profile_for_colab

   export_profile_for_colab(Store(), "<profile-id>", "./colab_bundle")
   ```
3. Upload `./colab_bundle` to Google Drive at `MyDrive/NaturalHandwriting/dataset/` and run `colab/01_finetune_stroke_diffusion.ipynb` and/or `colab/02_finetune_diffusionpen_scans.ipynb` on Colab Pro.

## Verification Results
- Ran `python3 -m unittest discover -s tests -p "test_*.py" -v`: **18/18 Python tests passed** (all 16 existing tests in `tests/test_workflows.py` plus 2 new tests in `tests/test_colab_export.py`).
- Validated both Colab `.ipynb` files as valid `nbformat == 4` JSON notebooks.
- *Not run locally:* `npm test` (no local `node_modules` directory installed here) and local `scripts/setup.sh` / `scripts/verify_model.py` (Python 3.11 + downloaded Luhman weights pending).
