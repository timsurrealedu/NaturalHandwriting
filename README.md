# NaturalHandwriting

A local notebook app that conditions a generative pen on your handwriting images. Text is synthesized as continuous, variable stroke trajectories. Equations, function graphs, and technical diagrams share the same editable ink format. Paper and `.slate-notebook` exports match the sibling Slate project.

**Current verification:** the browser app, Flexcil PDF & image reference import, digital capture, profile backups, Colab dataset export / `.pt` checkpoint import, humanizer engine, open tables, top-down trees, technical drawings, playback, all export formats, and the PyTorch neural pen (CPU parity verified against upstream TensorFlow, max absolute error `1.55e-5`) have been tested. Local chat (`ollama` / `qwen3-vl:4b`) is optional and not installed in this environment. Personal style fidelity also needs review with your own samples or Colab Pro fine-tuning.

## Open the app

The release includes the compiled browser app. Python 3.11 or newer can open the workspace immediately, including reference collection, technical drawings, and saved notebooks:

```powershell
.\scripts\launch.ps1
```

On Linux:

```bash
bash scripts/launch.sh
```

Open **http://127.0.0.1:8765**. Stop the service with Ctrl+C. On Windows, if script execution is restricted, use `powershell -ExecutionPolicy Bypass -File .\scripts\launch.ps1` for this invocation, or run `python -m backend.server`.

## Install the local pen and chat models

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download) once. From the project or extracted release folder, run:

```powershell
.\scripts\setup.ps1
```

```bash
bash scripts/setup.sh
```

The setup script:

1. Installs a project-local Python 3.11 environment.
2. Installs pinned PyTorch and imaging dependencies. The default CUDA 12.6 build targets an NVIDIA PC; use `-CpuOnly` on Windows or `--cpu` on Linux for CPU inference.
3. Uses the prebuilt browser app, or builds it if absent. A source checkout needs Node.js 22.14 or newer for this step.
4. Downloads the original 40.5 MB handwriting checkpoint and the original Keras MobileNetV2 image encoder. Downloads are atomic and checksummed.
5. Runs the CPU comparison against the unmodified upstream TensorFlow writer, covering style features, masked attention, noise predictions, pen lifts, and reverse diffusion steps. It records a verification report bound to the weights and inference code.
6. Pulls `qwen3-vl:4b` for local chat and optional vision labeling. Ollama must be running; on Linux start `ollama serve` if its service is not active. Windows supports `-SkipChat` to prepare just the pen.

The Python environments and CUDA libraries are substantial downloads; allow several GB of free disk space in addition to the chat model. Once installed, processing stays on the PC and requires no internet connection. The interface reports separate pen and chat readiness. A failed install can be resumed by running setup again. A failed numerical comparison leaves neural generation disabled.

## Teach it your handwriting

Create a profile in **Your style**, then choose **Add images**. PNG, JPEG, WebP photographs/scans, and **Flexcil PDF** (`.pdf`) exports are supported. For PDFs, switch pages, crop specific lines/diagrams, or enable **Auto-slice all detected lines in this crop** to extract an entire page of line references at once; vector paths inside Flexcil PDFs are also inspected to infer slant, baseline drift, and hand tremor while keeping `motionSource` accurately marked as inferred. Clear, dark ink on light paper works best. Use multiple samples to cover different letter combinations and natural variations. English and Indonesian text use the checkpoint's Latin alphabet.

Image references alone are sufficient for style conditioning; transcription is optional. The local vision model can suggest a label, which you review before saving. Original images and processed crops are retained in your profile. Long isolated paper rules can be removed from text references; drawing and symbol marks are preserved.

For a particular math mark, choose **Math symbol** and label the crop with the actual character, such as `∫`, `θ`, or `→`. Multiple examples supply shape variants. **Record sample** optionally captures real point timing and stylus pressure. Mouse and finger pressure is estimated. Labeled recordings retain their sampled pressure and timing when reused. Photographic stroke order, timing, and pressure are inferred rather than measured.

Image symbol extraction requires the imaging dependencies from setup. New words still require the verified neural model; a symbol crop is not an alphabet font. Drawing references inform the pen profile, while technical shapes come from geometric construction. General illustration generation is outside this version.

**Back up profile** downloads a `.nhprofile` archive containing original images, processed references, recorded samples, labels, and checksums. **Restore a profile backup** creates a separate profile without overwriting the existing one. App data is deliberately separate from source code and release folders.

## Compose and write

Describe a page in English or Indonesian. The local composer returns a draft for review. Edit exact text, LaTeX, graph functions or data points, and diagram elements before choosing **Write in my handwriting**. Paper can be boxed, lined, blank, or dotted, with adjustable spacing.

Direct commands also work without the chat model:

```text
/text Catatan hari ini
/math \frac{dy}{dx} = 2x
/plot sin(x)
/table Topic | Note
Vectors | Direction
Trees | Hierarchy
/tree Main Idea > Subtopic A, Subtopic B
/diagram arrow
```

Use **Edit directly** to start a draft without chat. Functions support `x`, `pi`, `e`, arithmetic, powers, and common single-argument math functions. Discontinuities and invalid domains are split instead of connected. Graph ranges and supplied data remain in the source. Enable handwritten axis labels in graph options when the neural pen or labeled number samples are available. Tables default to **open** cross-bar rules (`open`, `full`, `horizontal`, `minimal`), trees default to **top-down** branching (`top-down`, `left-right` with `underline`, `none`, `box`, `pill`, or `circle` nodes), and diagrams support `line`, `arrow`, `curved_arrow`, `rectangle`, `rounded`, `circle`, `triangle`, `diamond`, `brace`, and `label`. Tune **Natural randomness** and layout defaults under **Your style → Profile & layout options**.

Unlabeled technical diagrams and graphs can be generated before model setup. New text, diagram labels, and most algebraic letterforms require the neural pen. Unsupported mathematical marks are constructed as provisional strokes when a construction exists and flagged for review. Add a personal symbol reference to replace that construction. A mark with no construction or reference produces an explicit error; content is not silently substituted.

Generation runs as a cancellable background job. Completed notebooks save automatically. **Saved** reopens the original strokes without generating them again. Playback supports pause, replay, scrubbing, skipping, and speed control. Select a block below the preview to regenerate just that block; all other stored strokes remain unchanged. If the replacement needs more space, write a new notebook to reflow it. Prior saved revisions are retained locally.

LaTeX is used to measure semantic layout through KaTeX. The generated page contains ink paths, including fractions, roots, limits, and scripts; it does not paste the math font into the output. Very large formulas should be split into smaller blocks. Formula character coverage follows the pen checkpoint plus the personal/provisional symbol inventory.

## Exports and Slate

| Export | Content |
| --- | --- |
| Slate notebook | Editable native Slate document JSON: pages, paper, pressure, stroke coordinates, and timing |
| Source notebook | The saved document plus the draft, block mapping, seeds, profile revision, and generation notes |
| SVG page | Selected page with vector ink and paper |
| PNG page | Selected page rasterized at double resolution |
| PDF notebook | Every page, with vector ink and paper at A4 scale |

Save a `.slate-notebook` export into your Slate vault. Slate recognizes native notebook files through its existing vault import. No changes to Slate are necessary. The integration test validates exports with Slate's actual `docSchema`. Regeneration creates new variation seeds; a fixed seed and unchanged profile reproduce the same trajectories on the same inference runtime. Saved ink is the durable representation across machines and runtime versions.

## Tablet access

Start the Windows service with `scripts\launch.ps1 -Lan`, or on Linux with `bash scripts/launch.sh --lan`. Open `http://<PC-local-IP>:8765` on a device on the same private network. In **Setup & pairing** on the PC, create a six-digit code and enter it on the tablet. Codes expire after five minutes and work once. The tablet uses the PC's model and data, with no cloud processing. Allow the service through the PC's private-network firewall if needed. Loopback-only access is the default.

## Data and development

Data defaults to `%LOCALAPPDATA%\NaturalHandwriting` on Windows and `~/.local/share/NaturalHandwriting` on Linux. `NATURAL_HANDWRITING_DATA` overrides this location. The store contains `profiles`, `notebooks`, and `models`. Reference originals stay in profiles; old notebook revisions stay beside their current document. Source notebooks are ordinary JSON files and can be inspected or backed up with the data folder. A running job is not resumed after the service restarts.

For source development:

```text
npm install
npm run build
python -m backend.server
```

For live development, run the backend and `npm run dev` in separate terminals. Vite proxies `/api` to the local backend. FastAPI is the preferred installed server; a shared stdlib HTTP adapter keeps reference collection and notebook viewing usable before dependencies are installed.

Checks:

```text
python -m unittest discover -s tests -p test_*.py
npm test
npm run build
node node_modules/@playwright/test/cli.js test
python scripts/verify_model.py
npm run package
```

Browser tests need Playwright's Chromium (`node node_modules/@playwright/test/cli.js install chromium`). Optional sibling integrations use Slate's schema and PDF.js to inspect exported PDF rendering. With no Slate installation, the main app still runs independently. The fixtures contain clearly synthetic ink for import tests, not personal handwriting quality evidence.

## Model provenance

The PyTorch inference port follows [Luhman & Luhman's original implementation](https://github.com/tcl9876/Diffusion-Handwriting-Generation/tree/26a2dc33648b26b49eb1d11af118e0dc71fa8698), pinned to commit `26a2dc33648b26b49eb1d11af118e0dc71fa8698`. It uses the original HDF5 checkpoint and the [Keras MobileNetV2 encoder](https://github.com/keras-team/keras/blob/v2.15.0/keras/applications/mobilenet_v2.py), including its normalization and padding conventions. The original MIT license and unmodified reference model are in `third_party/luhman`.

Local chat optionally uses [Ollama's Qwen3-VL 4B model](https://ollama.com/library/qwen3-vl:4b). GPU package installation follows [PyTorch's CUDA/CPU wheel instructions](https://pytorch.org/get-started/previous-versions/#v280). The base Luhman pen uses inference-time image conditioning; for stronger personal style matching, export your dataset from **Profile & layout options → Export Colab dataset**, fine-tune on Google Colab Pro using `colab/01_finetune_stroke_diffusion.ipynb`, and import the resulting `.pt` file via **Import Colab checkpoint (.pt)**. The app preserves your references and generated ink so fidelity can be evaluated and improved with additional examples.

## Cross-project CLI & reusable skill

You can render personal handwriting (PNG, vector PDF, or unwrapped `.slate-notebook`) from any directory using `scripts/render_handwriting.py` and the reusable skill in `skills/natural-handwriting/SKILL.md`:

```bash
/path/to/NaturalHandwriting/.venv/bin/python \
  /path/to/NaturalHandwriting/scripts/render_handwriting.py \
  --title "Lecture Notes" \
  --text "Probability and Security review." \
  --paper lined \
  --formats png,pdf,slate \
  --out-dir ./out
```

Use `--spec path/to/spec.json` or `--stdin` for multi-block `PageSpec` documents (`heading`, `text`, `math`, `plot`, `table`, `tree`, `diagram`), and `--list-profiles` to inspect available profiles.

## Phone workflow (Telegram bot on OCI)

You can draft and render sheets from your phone with your laptop off using `bot/telegram_bot.py` (`nh-bot.service`, deployed via `deploy/oci/`). It drafts `timmy-voice` prose via Antigravity CLI (`agy -p` with `gemini-helium-high` on your Google AI Pro plan when signed in) with automatic fallback to the Gemini REST API (`gemini-2.5-flash` via `GEMINI_API_KEY`), runs pre-flight validation, and renders on a warm Google Colab T4 session (`nh-oci`) that auto-stops after **30 minutes idle**.

Optional drafter env vars in `/etc/oci-homelab/nh-bot.env`: `NH_DRAFT_BACKEND=auto|agy|gemini` (default `auto`), `NH_AGY_MODEL=gemini-helium-high`, and `NH_GEMINI_MODEL=gemini-2.5-flash`.

### Telegram commands

| Command | Action |
| --- | --- |
| `/start` or `/help` | Show quick usage and supported file types |
| `/status` | Check active drafter/model, Colab T4 session state (warm/idle countdown/stopped), and active draft |
| `/model` | Show inline model picker buttons, or send `/model helium\|neon\|carbon\|auto\|gemini\|<id>` to switch live (saved across restarts) |
| `/login` | Sign in (or re-authenticate) Antigravity CLI (`agy login --no-browser`) directly from Telegram |
| `/new` | Clear the active draft so the next prompt starts a fresh sheet |
| `/new <prompt>` | Immediately start a fresh draft, replacing any active draft |
| `/cancel` | Clear the active draft |
| `/stopgpu` | Stop the warm Colab T4 session (`nh-oci`) immediately |

### Phone workflow

1. **Send input:** Upload a `.pptx`, `.pdf`, photo/image (`.png`, `.jpg`, `.webp`), `.txt`, or `.md` file (20 MB max) with an optional caption, or send a plain-text prompt.
2. **Review & revise:** The bot returns a `timmy-voice` preview (no em-dashes, concise handwritten length). Reply with plain text to tweak the active draft, or tap **Shorter**, **More Detail**, or **Cancel**.
3. **Render & download:** Tap **Render Yellow** or **Render White**. The bot sends **PNG previews** in chat, the **vector PDF**, and a **Send .slate-notebook** button (keeps the latest 10 jobs).

### OCI maintenance (run via SSH on `<oci-host>`)

```bash
# View recent logs
sudo journalctl -u nh-bot.service -n 30 --no-pager

# Restart service
sudo systemctl restart nh-bot.service

# Update code and restart
git -C /opt/nh-bot/repo pull --ff-only && sudo systemctl restart nh-bot.service

# Sign in Antigravity CLI once (Google AI Pro plan -> Gemini Helium)
~/.local/bin/agy login --no-browser

# Re-authenticate Colab OAuth if token expires
PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
  XDG_DATA_HOME=/opt/nh-bot/keyring \
  XDG_CONFIG_HOME=/opt/nh-bot/config \
  /opt/nh-bot/.venv/bin/colab usage
```

Do not share the same Telegram bot token with another `getUpdates` poller (such as `approval-bridge.service`), or Telegram will return `409 Conflict`. Outbound-only alert senders (like Alertmanager) can share the token safely.
