# Agent guide

Read `README.md` for setup and workflows, `PROJECT.md` for architecture, and
`VERIFICATION.md` for tested behavior and outstanding validation.

## Product requirements

- Generate continuous, variable handwriting conditioned on reference images.
  Images alone must be usable; recorded pen samples are optional. Do not replace
  unavailable neural text with a handwriting font or fixed alphabet templates.
- Support English/Indonesian text, mathematical notation, function/data graphs,
  arrows, and technical diagrams. Review drafts before generating ink.
- Keep inference and storage local to the Windows/Linux PC. Tablet browsers use
  the PC through authenticated private-LAN pairing.
- Preserve saved strokes when reopening notebooks. Regenerating a selected block
  must preserve every other block's stroke IDs, coordinates, pressure, and timing.
- Image-derived pressure and timing are inferred. Recordings can contain measured
  stylus pressure and timing. Keep that distinction visible and accurate.

## Workspace and compatibility

- The parent `Projects/AGENTS.md` applies. This workspace is Syncthing-backed;
  never switch branches in place. Use an isolated worktree outside the synced
  workspace for branch work.
- Slate is at `../Slate`. Inspect it read-only for compatibility; do not change
  sibling projects without an explicit request.
- Native `.slate-notebook` exports are full SlateDocument JSON, without a wrapper
  or NaturalHandwriting metadata. A4 is 794 x 1123 logical pixels; lined paper's
  first baseline is y=74 with x=52 margins; grid spacing defaults to 24.
- Preview and exports share the Slate pressure renderer and paper geometry.
  Use the sibling's actual document schema when validating integration.
- Keep profiles, model weights, environments, build output, caches, and test
  output out of Git. Test fixtures are synthetic, not evidence of personal style.
- Dated folders and ZIPs in `releases/` are immutable. Use a new version for a
  replacement release; `npm run package` excludes machine-local data.

## Models and implementation

- `src/` contains the React/TypeScript workspace, image/digital capture, KaTeX
  layout measurement, playback, and vector/raster exports. `backend/` contains
  profiles, storage, model inference, semantic layout, jobs, and the HTTP service.
- Keep the Python HTTP adapter usable before ML dependencies are installed.
  Import heavyweight model/imaging libraries lazily.
- The PyTorch pen follows the pinned upstream implementation in
  `third_party/luhman/nn.py` and its original weights. Preserve its MIT license.
  Revision and provenance are documented in `README.md`.
- The original Keras MobileNetV2 encoder weights and padding are required.
  Independently trained torchvision weights are not interchangeable.
- Changes to inference must pass `scripts/verify_model.py`. Readiness requires
  the passing report to match the source and both model asset hashes. Do not
  bypass the gate or manufacture a passing report.
- Numerical parity is separate from personal handwriting fidelity. Neither
  neural nor Ollama inference was executed in the initial development environment;
  consult `VERIFICATION.md` and report any remaining limits honestly.
- Math layout uses KaTeX measurements; output contains ink paths, not pasted math
  fonts. Unsupported constructed symbols stay flagged as provisional until a
  personal reference replaces them.
- Preserve atomic saves, cancellable jobs, same-origin authentication, and the
  bounded AST evaluator for graph expressions. Do not evaluate arbitrary code.
- Use Slate's quiet workspace styling, accessible native controls, visible focus,
  touch targets, dark theme, and reduced-motion support.

## Setup and checks

Use Node.js 22.14+ and a project-local Python 3.11 environment for the model stack.
Windows setup: `scripts/setup.ps1`; Linux: `bash scripts/setup.sh`. CPU options
are `-CpuOnly` and `--cpu`. The scripts install dependencies, download weights,
run parity verification, and prepare local Ollama `qwen3-vl:4b`.

For manual development launches, set `NATURAL_HANDWRITING_DATA` to a task-local
directory under `.local/` so experiments do not touch the user's normal data.
Launch with `scripts/launch.ps1` or `bash scripts/launch.sh`; LAN access is opt-in.
CLI batch rendering (`scripts/render_handwriting.py`) defaults to Colab GPU
(`--backend colab`) with automatic local fallback (`--backend local`).

Run checks appropriate to the change:

```text
npm run build
npm test
python -m unittest discover -s tests -p test_*.py
node node_modules/@playwright/test/cli.js test
python scripts/verify_model.py
git diff --check
```

The model check needs installed dependencies and downloaded weights. Browser
tests need Playwright Chromium and use isolated `.local` data. Documentation-only
changes do not require rerunning the model or browser suite. Describe what was
tested and what remains unverified when handing off work.

## Post-approval release & sync workflow

After the user approves any change (visual preview approved for rendering or
handwriting changes, or explicit approval for code, bot, skill, or doc changes),
complete all four sync targets in order:

1. **ArchWindows / cross-OS sync (`SYNC-STATE.md`):** Update `SYNC-STATE.md`
   (OS, timestamp, `Branch: main`, `Git Status: pushed (...)`, concise
   `Next / Notes`) and run `git diff --check` plus checks appropriate to the
   change. Never switch branches in place in this Syncthing-backed workspace;
   `SYNC-STATE.md` and `ArchWindows/skills-optional/` sync to Windows via
   Syncthing.
2. **GitHub (`origin main`):** Stage only scoped tracked files (never `.local/`,
   `data/`, profiles, weights, or PDFs), commit cleanly, and run
   `git push origin main`.
3. **SkillGate & ArchWindows skill sync (`natural-handwriting`):** Re-sync
   `skills/natural-handwriting/` into `ArchWindows/skills-optional/natural-handwriting/`
   (which Syncthing mirrors to Windows) via SkillGate (never `npx skills add -g`):
   - Arch:
     `uv run --directory /home/timsurreal/Documents/Workspace/Projects/Tools/skillgate skillgate install /home/timsurreal/Documents/Workspace/Projects/Tools/NaturalHandwriting --skill natural-handwriting --force`
   - Windows:
     `uv run --directory C:\Users\timsurreal\Documents\Workspace\Projects\Tools\skillgate skillgate install C:\Users\timsurreal\Documents\Workspace\Projects\Tools\NaturalHandwriting --skill natural-handwriting --force`
   Verify `skills/natural-handwriting/SKILL.md` matches
   `ArchWindows/skills-optional/natural-handwriting/SKILL.md` (`diff -u`).
4. **OCI Telegram bot deploy (`oci-nh` / `nh-bot.service`):** Pull latest `main`
   and update the service via SSH alias `oci-nh` (defined in local
   `~/.ssh/config`; if missing on another device, ask the user rather than
   hardcoding IPs or key paths in Git):
   - Code, bot, or renderer changes:
     `ssh oci-nh "git -C /opt/nh-bot/repo pull --ff-only && sudo systemctl restart nh-bot.service && sudo systemctl is-active nh-bot.service"`
     and check `sudo journalctl -u nh-bot.service -n 15 --no-pager` for clean startup.
   - If `deploy/oci/nh-bot.service` changed, run
     `sudo install -m 0644 /opt/nh-bot/repo/deploy/oci/nh-bot.service /etc/systemd/system/nh-bot.service && sudo systemctl daemon-reload`
     before restarting.
   - If `deploy/oci/requirements-bot.txt` changed, run
     `/opt/nh-bot/.venv/bin/pip install -q -r /opt/nh-bot/repo/deploy/oci/requirements-bot.txt`
     before restarting.
   - Docs-only changes (`AGENTS.md`, `README.md`, `SYNC-STATE.md`):
     `ssh oci-nh "git -C /opt/nh-bot/repo pull --ff-only"` (no restart needed).
   - Remote Colab GPU bundles auto-upload whenever `backend/*.py` hashes change;
     no manual Colab push is required.

Never commit raw IP addresses, usernames, or SSH key paths into tracked files.
