"""Optional lazy-loaded PARSeq OCR verifier for closed-loop handwriting rejection sampling."""
import importlib.util
import os
import threading
from pathlib import Path

_AMBIGUOUS_CASE_CHARS = frozenset('cosuvwxzpk')
_VERIFIER_LOCK = threading.Lock()
_VERIFIER_SINGLETON = None


def is_available() -> bool:
    """Return True if optional PARSeq verifier dependencies are importable without loading them."""
    try:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ('torch', 'timm', 'numpy', 'PIL', 'nltk')
        )
    except Exception:
        return False


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def match_target(pred: str, target: str, mean_conf: float, min_conf: float) -> tuple[bool, bool, float]:
    """Check whether OCR prediction matches target with strict typo/digit/case rules.

    Returns (passed, exact_case, edit_similarity).
    """
    pred_clean = (pred or '').strip()
    target_clean = (target or '').strip()
    sim = 1.0 - _edit_distance(pred_clean, target_clean) / max(len(pred_clean), len(target_clean), 1)
    if not target_clean or not pred_clean:
        return False, False, sim
    if ' ' not in target_clean and ' ' in pred_clean:
        return False, False, sim

    if len(target_clean) == 1:
        mean_thresh, min_thresh = 0.45, 0.45
    elif len(target_clean) <= 3:
        mean_thresh, min_thresh = 0.74, 0.42
    else:
        mean_thresh, min_thresh = 0.75, 0.48

    if pred_clean == target_clean:
        passed = (mean_conf >= mean_thresh) and (min_conf >= min_thresh)
        return passed, True, 1.0

    if len(pred_clean) != len(target_clean) or pred_clean.lower() != target_clean.lower():
        return False, False, sim

    # Digits and punctuation must match verbatim; only visually identical print case pairs are allowed.
    for p_ch, t_ch in zip(pred_clean, target_clean):
        if p_ch == t_ch:
            continue
        if not t_ch.isalpha() or t_ch.lower() not in _AMBIGUOUS_CASE_CHARS:
            return False, False, sim

    passed = (mean_conf >= mean_thresh + 0.04) and (min_conf >= min_thresh + 0.05)
    return passed, False, sim


def render_strokes_for_ocr(rows, pad: int = 18, img_h: int = 48, stroke_w: int = 3):
    """Decode (T, 3) [dx, dy, lift] Luhman strokes into a crisp white-background RGB PIL Image."""
    from PIL import Image, ImageDraw

    positions = []
    x, y = 0.0, 0.0
    current = []
    for dx, dy, lift in rows:
        x, y = x + float(dx), y - float(dy)
        if lift > 0.5:
            if len(current) > 1:
                positions.append(current)
            current = [(x, y)]
        else:
            current.append((x, y))
    if len(current) > 1:
        positions.append(current)

    # Drop tiny initial stray dot if present (mirrors Builder._neural_aligned)
    if len(positions) >= 2 and len(positions[0]) <= 3:
        xs0 = [p[0] for p in positions[0]]
        ys0 = [p[1] for p in positions[0]]
        xs1 = [p[0] for p in positions[1]]
        if (max(xs0) - min(xs0)) < 1.0 and (max(ys0) - min(ys0)) < 1.0 and (min(xs1) - max(xs0)) > 3.5:
            positions = positions[1:]

    pts = [p for st in positions for p in st]
    if not pts:
        return None
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    raw_h = max(maxy - miny, 0.5)
    raw_w = max(maxx - minx, 0.5)

    scale = (img_h - 14) / raw_h
    w = max(int(round(raw_w * scale)) + 2 * pad, img_h)
    img = Image.new('RGB', (w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    oy = (img_h - raw_h * scale) * 0.5
    r = stroke_w * 0.5
    for st in positions:
        spts = [((px - minx) * scale + pad, (py - miny) * scale + oy) for px, py in st]
        for i, (cx, cy) in enumerate(spts):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0))
            if i > 0:
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)
    return img


def _default_hub_dir() -> Path | None:
    candidates = []
    env_data = os.environ.get('NATURAL_HANDWRITING_DATA')
    if env_data:
        candidates.append(Path(env_data) / 'models' / 'torch_hub')
    candidates.append(Path('.local/timothy_run/models/torch_hub'))
    candidates.append(Path('models/torch_hub'))
    for path in candidates:
        if path.exists():
            return path
    return candidates[0] if candidates else None


class WordVerifier:
    """Batched PARSeq recognizer for verifying synthesized neural word candidates."""

    def __init__(self, hub_dir=None):
        import torch

        self.torch = torch
        target_hub = Path(hub_dir) if hub_dir is not None else _default_hub_dir()
        if target_hub is not None:
            target_hub.mkdir(parents=True, exist_ok=True)
            torch.hub.set_dir(str(target_hub))
        self.model = torch.hub.load('baudm/parseq', 'parseq', pretrained=True, trust_repo=True).eval()

    def verify_batch(self, rows_list, target: str) -> list[dict]:
        import numpy as np
        from PIL import Image

        imgs = []
        valid_indices = []
        for idx, rows in enumerate(rows_list):
            img = render_strokes_for_ocr(rows)
            if img is not None:
                imgs.append(img)
                valid_indices.append(idx)

        results = [
            {'pred': '', 'mean_conf': 0.0, 'min_conf': 0.0, 'passed': False, 'exact_case': False, 'edit_sim': 0.0}
            for _ in rows_list
        ]
        if not imgs:
            return results

        tensors = []
        for img in imgs:
            im = img.convert('RGB').resize((128, 32), Image.Resampling.BICUBIC)
            t = self.torch.from_numpy(np.array(im, dtype=np.float32)).permute(2, 0, 1) / 255.0
            tensors.append((t - 0.5) * 2.0)
        batch = self.torch.stack(tensors, dim=0)

        with self.torch.inference_mode():
            logits = self.model(batch)
            probs = logits.softmax(-1)
            preds, confs = self.model.tokenizer.decode(probs)

        for idx, pred_str, conf_tensor in zip(valid_indices, preds, confs):
            c_list = conf_tensor.tolist()
            mean_c = sum(c_list) / len(c_list) if c_list else 0.0
            min_c = min(c_list) if c_list else 0.0
            passed, exact_case, sim = match_target(pred_str, target, mean_c, min_c)
            results[idx] = {
                'pred': pred_str.strip(),
                'mean_conf': mean_c,
                'min_conf': min_c,
                'passed': passed,
                'exact_case': exact_case,
                'edit_sim': sim,
            }
        return results


def get_verifier(hub_dir=None) -> WordVerifier:
    """Return process-wide cached WordVerifier instance."""
    global _VERIFIER_SINGLETON
    with _VERIFIER_LOCK:
        if _VERIFIER_SINGLETON is None:
            _VERIFIER_SINGLETON = WordVerifier(hub_dir=hub_dir)
        return _VERIFIER_SINGLETON
