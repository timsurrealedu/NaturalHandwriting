# NaturalHandwriting — Google Colab Pro Training Suite

Use these notebooks to upgrade from zero-shot conditioning to **personalized non-deterministic style fine-tuning** using **both** your live recorded strokes and scanned paper photos.

## Workflow
1. Collect 100–250 samples in the local app (**Record sample** for digital strokes + **Add images** for paper scans, including math symbols and basic drawings).
2. Export your profile into a Colab-ready folder:
   ```python
   from backend.storage import Store
   from backend.colab_export import export_profile_for_colab

   store = Store()
   export_profile_for_colab(store, "<profile-id>", "/path/to/export_bundle")
   ```
3. Upload `/path/to/export_bundle` to Google Drive at `MyDrive/NaturalHandwriting/dataset/`.
4. Run on **Google Colab Pro (L4 24GB or A100)**:
   - `01_finetune_stroke_diffusion.ipynb` — Fine-tunes continuous stroke diffusion `(dx, dy, pen_lift)` on your recorded trajectories + IAM replay for editable Slate vector ink.
   - `02_finetune_diffusionpen_scans.ipynb` — Few-shot fine-tunes DiffusionPen (SD v1.5 latent diffusion) on your scanned paper line crops for authentic ink/paper realism.
