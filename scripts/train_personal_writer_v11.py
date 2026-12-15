"""Train V11 personal Luhman Writer warm-started from V10 for airy, unwarped multi-digit numbers (hundreds, thousands, decimals)."""
import copy
import json
import math
import random
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

WORK = Path('/content/train_work_v11')
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = Path('/content/train_bundle_v11.zip')
if BUNDLE.is_file():
    with zipfile.ZipFile(BUNDLE, 'r') as zf:
        zf.extractall(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from neural import CHARS, load_image_encoder, load_writer  # noqa: E402

QA_ITEMS = [
    ('7542', 3),
    ('480', 3),
    ('2.57', 3),
    ('-0.459', 3),
    ('4.75', 3),
    ('1489', 3),
    ('2457', 3),
    ('0.245', 3),
    ('0.457', 3),
    ('18.67', 3),
    ('219.3', 3),
    ('0.0387', 3),
    ('3.1416', 3),
    ('240', 3),
    ('360', 3),
    ('600', 3),
    ('1024', 3),
    ('9841', 3),
    ('2', 4),
    ('4', 4),
    ('5', 4),
    ('7', 4),
    ('berwenang.', 1),
    ('Konsekuensi', 1),
]


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_pure_number(lbl: str) -> bool:
    return bool(lbl) and any(c.isdigit() for c in lbl) and all(c in '0123456789.-,' for c in lbl)


def _numeric_step_length(text: str, steps_mult: float = 1.0) -> int:
    tot = 8.0
    for ch in text:
        if ch in '046789':
            tot += 22.0
        elif ch in '235':
            tot += 18.0
        elif ch == '1':
            tot += 13.0
        else:
            tot += 10.0
    length = max(40, int(round(tot * steps_mult)))
    return ((length + 7) // 8) * 8


class SpacedNumbersDataset(Dataset):
    def __init__(self, lines_path: Path, words_path: Path, samples_per_epoch: int = 800):
        self.lines = [json.loads(l) for l in lines_path.read_text(encoding='utf-8').splitlines() if l.strip()]
        self.words = [json.loads(l) for l in words_path.read_text(encoding='utf-8').splitlines() if l.strip()]
        self.samples_per_epoch = samples_per_epoch

        w_rare = set('wWHFMKAIqVRL')
        self.word_weights = []
        for w in self.words:
            lbl = w['label']
            if _is_pure_number(lbl) and len(lbl) >= 3:
                self.word_weights.append(11.0)
            elif _is_pure_number(lbl) and len(lbl) == 2:
                self.word_weights.append(8.5)
            elif len(lbl) <= 4 and any(c.isdigit() or c.isupper() for c in lbl) and not lbl.isdigit():
                self.word_weights.append(8.5)
            elif len(lbl) == 1 and lbl.isdigit():
                self.word_weights.append(5.5)
            elif any(c in w_rare for c in lbl):
                self.word_weights.append(3.0)
            else:
                self.word_weights.append(1.0)
        tot = sum(self.word_weights)
        self.word_probs = [x / tot for x in self.word_weights]

    def __len__(self):
        return self.samples_per_epoch

    def _stitch_words(self, k: int):
        idxs = np.random.choice(len(self.words), size=k, replace=True, p=self.word_probs)
        chosen = [self.words[i] for i in idxs]
        seq_parts, labels = [], []
        prev_base_y, prev_end_y = 0.0, 0.0
        for idx_w, w in enumerate(chosen):
            arr = np.array(w['seq'], dtype=np.float32)
            base_off = float(w.get('base_off', 0.0))
            end_dy = float(w.get('end_dy', 0.0))
            if idx_w > 0:
                gap_x = random.uniform(2.4, 4.0)
                jump_dy_down = -base_off - (prev_end_y - prev_base_y) + random.uniform(-0.16, 0.16)
                arr[0, 0] = gap_x
                arr[0, 1] = -jump_dy_down
                arr[0, 2] = 1.0
            seq_parts.append(arr)
            labels.append(w['label'])
            prev_base_y, prev_end_y = base_off, end_dy
        return np.concatenate(seq_parts, axis=0), ' '.join(labels)

    def _augment(self, arr: np.ndarray, is_num: bool) -> np.ndarray:
        if is_num:
            sx = random.uniform(0.96, 1.04)
            sy = random.uniform(0.96, 1.04)
            shear = random.uniform(-0.014, 0.014)
        else:
            sx = random.uniform(0.95, 1.05)
            sy = random.uniform(0.96, 1.04)
            shear = random.uniform(-0.024, 0.024)
        arr[:, 0] = arr[:, 0] * sx + shear * arr[:, 1]
        arr[:, 1] = arr[:, 1] * sy
        pen_down = arr[:, 2] < 0.5
        if pen_down.any():
            arr[pen_down, 0] += np.random.normal(0.0, 0.009, size=pen_down.sum()).astype(np.float32)
            arr[pen_down, 1] += np.random.normal(0.0, 0.009, size=pen_down.sum()).astype(np.float32)
        return arr

    def __getitem__(self, idx):
        r = random.random()
        if r < 0.56:
            i = int(np.random.choice(len(self.words), p=self.word_probs))
            w = self.words[i]
            arr = np.array(w['seq'], dtype=np.float32)
            label = w['label']
            is_num = _is_pure_number(label)
        elif r < 0.80:
            arr, label = self._stitch_words(2)
            is_num = all(_is_pure_number(tok) for tok in label.split())
        else:
            row = random.choice(self.lines)
            arr = np.array(row['seq'], dtype=np.float32)
            label = row['label']
            is_num = False
        arr = self._augment(arr, is_num=is_num)
        tokens = [CHARS.index(c) + 2 for c in label] + [1, 1]
        return torch.from_numpy(arr), torch.tensor(tokens, dtype=torch.long)


class ValDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        self.rows = [json.loads(l) for l in jsonl_path.read_text(encoding='utf-8').splitlines() if l.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        arr = np.array(row['seq'], dtype=np.float32)
        tokens = [CHARS.index(c) + 2 for c in row['label']] + [1, 1]
        return torch.from_numpy(arr), torch.tensor(tokens, dtype=torch.long)


def collate_batch(batch):
    max_s = max(x.shape[0] for x, _ in batch)
    max_c = max(t.shape[0] - 2 for _, t in batch)
    T = min(1600, ((max(max_s + 24, max_c * 18) + 7) // 8) * 8)
    max_t = max(t.shape[0] for _, t in batch)
    B = len(batch)
    strokes = torch.zeros((B, T, 2), dtype=torch.float32)
    lifts = torch.ones((B, T, 1), dtype=torch.float32)
    tokens = torch.zeros((B, max_t), dtype=torch.long)
    loss_mask = torch.zeros((B, T, 1), dtype=torch.float32)
    for i, (arr, tok) in enumerate(batch):
        n = min(T, arr.shape[0])
        strokes[i, :n] = arr[:n, :2]
        lifts[i, :n, 0] = arr[:n, 2]
        tokens[i, :tok.shape[0]] = tok
        loss_mask[i, :min(T, n + 24), 0] = 1.0
    return strokes, lifts, tokens, loss_mask


def prep_style_tensors(work_dir: Path, train_rows: list[dict], encoder, device, limit=16):
    seen = []
    for r in train_rows:
        if '_r' not in r['id'] and len(r['label']) >= 22:
            p = work_dir / r['image_file']
            if p.is_file() and p not in seen:
                seen.append(p)
    chosen = seen[::max(1, len(seen) // limit)][:limit]
    tensors = []
    with torch.inference_mode():
        for p in chosen:
            img = Image.open(p).convert('L')
            nw = max(96, int(round(img.width * 96 / max(1, img.height))))
            nw = min(2048, ((nw + 31) // 32) * 32)
            resized = img.resize((min(nw, max(1, int(round(img.width * 96 / max(1, img.height))))), 96), Image.Resampling.BILINEAR)
            canvas = Image.new('L', (nw, 96), 255)
            canvas.paste(resized, (0, 0))
            t = torch.from_numpy(np.asarray(canvas).copy())[None, None].to(device)
            tensors.append(encoder(t).cpu())
    return tensors


@torch.inference_mode()
def generate_cfg(writer, text, style, beta, alpha, device, seed=42, cfg_scale=1.9):
    tokens = [CHARS.index(c) + 2 for c in text] + [1, 1]
    if len(text) == 1:
        length = 16
    elif _is_pure_number(text) and len(text) >= 2:
        length = _numeric_step_length(text, 1.0)
    else:
        length = max(32, int(round(len(text) * 16.5)))
        length = ((length + 7) // 8) * 8
    gen = torch.Generator(device=device).manual_seed(seed)
    rand = lambda: torch.randn((1, length, 2), generator=gen, device=device)
    value = rand()
    tok_cond = torch.tensor([tokens], dtype=torch.long, device=device)
    st_cond = style.to(device)
    if cfg_scale > 1.0:
        tok_uncond = torch.tensor([[1, 1] + [0] * (len(tokens) - 2)], dtype=torch.long, device=device)
        st_uncond = torch.zeros_like(st_cond)
    for index in range(59, -1, -1):
        sigma = alpha[index].sqrt().reshape(1, 1, 1)
        if cfg_scale > 1.0:
            v_in = torch.cat([value, value], dim=0)
            t_in = torch.cat([tok_cond, tok_uncond], dim=0)
            s_in = torch.cat([st_cond, st_uncond], dim=0)
            sig_in = sigma.expand(2, 1, 1)
            noise_both, lifts_both, _ = writer(v_in, t_in, sig_in, s_in)
            eps_c, eps_u = noise_both[:1], noise_both[1:]
            noise = eps_u + cfg_scale * (eps_c - eps_u)
            lifts = lifts_both[:1]
        else:
            noise, lifts, _ = writer(value, tok_cond, sigma, st_cond)
        next_alpha = alpha[index - 1] if index > 1 else 1.0
        value = (value - (1 - alpha[index]).sqrt() * noise) / (1 - beta[index]).sqrt()
        value = value + rand() * torch.sqrt(torch.as_tensor(1 - next_alpha, device=device))
    return torch.cat([value, lifts], dim=-1)[0].cpu().numpy()


def filter_leading_speck(paths):
    if len(paths) >= 2 and len(paths[0]) <= 3:
        xs0, ys0 = [p[0] for p in paths[0]], [p[1] for p in paths[0]]
        xs1 = [p[0] for p in paths[1]]
        if (max(xs0) - min(xs0)) < 1.0 and (max(ys0) - min(ys0)) < 1.0 and (min(xs1) - max(xs0)) > 3.5:
            return paths[1:]
    return paths


def decode_and_render_sheet(writer, style, beta, alpha, device, out_path: Path, cfg_scale: float, step: int):
    row_h = 52
    w = 1120
    h = 40 + len(QA_ITEMS) * row_h
    sheet = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), f'V11 Step {step} | CFG={cfg_scale:.1f} | Airy Multi-Digit Numbers, 2/4/5/7 & Prose', fill=(25, 55, 130))
    for i, (text, n_seeds) in enumerate(QA_ITEMS):
        y0 = 36 + i * row_h
        draw.line([(0, y0), (w, y0)], fill=(230, 230, 230), width=1)
        draw.text((14, y0 + 16), text, fill=(30, 100, 45))
        col_w = (w - 130) // n_seeds
        for s_i in range(n_seeds):
            rows = generate_cfg(writer, text, style, beta, alpha, device, seed=700 + i * 19 + s_i * 1009, cfg_scale=cfg_scale)
            paths, x, y, cur = [], 0.0, 0.0, []
            for dx, dy, lift in rows:
                x, y = x + float(dx), y - float(dy)
                if lift > 0.5:
                    if len(cur) > 1:
                        paths.append(cur)
                    cur = [(x, y)]
                else:
                    cur.append((x, y))
            if len(cur) > 1:
                paths.append(cur)
            paths = filter_leading_speck(paths)
            pts = [p for path in paths for p in path]
            if pts:
                minx, miny = min(p[0] for p in pts), min(p[1] for p in pts)
                maxx, maxy = max(p[0] for p in pts), max(p[1] for p in pts)
                sc = min(30.0 / max(maxy - miny, 0.5), (col_w - 24) / max(maxx - minx, 1.0))
                x_off = 120 + s_i * col_w
                for path in paths:
                    dpts = [((p[0] - minx) * sc + x_off, (p[1] - miny) * sc + y0 + 11) for p in path]
                    if len(dpts) >= 2:
                        draw.line(dpts, fill=(18, 24, 38), width=2)
    sheet.save(out_path)


def is_emb(name: str) -> bool:
    return 'text_style_encoder.emb' in name


def is_attn(name: str) -> bool:
    return any(k in name for k in ('att_layers', 'enc3', 'enc5'))


def main():
    set_seed(2026)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Training V11 on device={device}', flush=True)

    train_ds = SpacedNumbersDataset(WORK / 'train_lines.jsonl', WORK / 'word_bank_v11.jsonl', samples_per_epoch=800)
    val_prose_ds = ValDataset(WORK / 'val_lines.jsonl')
    val_math_ds = ValDataset(WORK / 'val_math_v11.jsonl')
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_batch, drop_last=True)
    val_prose_loader = DataLoader(val_prose_ds, batch_size=min(16, len(val_prose_ds)), shuffle=False, collate_fn=collate_batch)
    val_math_loader = DataLoader(val_math_ds, batch_size=min(16, len(val_math_ds)), shuffle=False, collate_fn=collate_batch)
    print(f'Train lines={len(train_ds.lines)}, V11 word bank={len(train_ds.words)}, Val prose={len(val_prose_ds)}, Val math={len(val_math_ds)}', flush=True)

    writer = load_writer(WORK / 'model_weights.h5')
    v10_ckpt_path = WORK / 'personal_stroke_denoiser_v10.pt'
    style_tensors = None
    if v10_ckpt_path.is_file():
        v10_state = torch.load(v10_ckpt_path, map_location='cpu', weights_only=True)
        writer.load_state_dict(v10_state['state_dict'], strict=True)
        print('Warm-started V11 cleanly from personal_stroke_denoiser_v10.pt', flush=True)
        if v10_state.get('styles'):
            style_tensors = [s.float() for s in v10_state['styles']]
    writer = writer.to(device)

    encoder = load_image_encoder(WORK / 'mobilenet_v2.h5').to(device)
    computed_styles = prep_style_tensors(WORK, train_ds.lines, encoder, device, limit=16)
    if style_tensors is None:
        style_tensors = computed_styles
    else:
        style_tensors = style_tensors + computed_styles[:max(0, 16 - len(style_tensors))]
    del encoder
    if device == 'cuda':
        torch.cuda.empty_cache()

    theta0 = {name: p.detach().clone() for name, p in writer.named_parameters()}
    emb_params = [p for n, p in writer.named_parameters() if is_emb(n)]
    attn_params = [p for n, p in writer.named_parameters() if not is_emb(n) and is_attn(n)]
    style_params = [p for n, p in writer.named_parameters() if not is_emb(n) and not is_attn(n)]

    beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=device))
    alpha = torch.cumprod(1 - beta, 0)

    ema_writer = copy.deepcopy(writer).eval()
    ema_writer.requires_grad_(False)
    ema_decay = 0.995

    total_steps = 2400
    warmup_steps = 100
    optimizer = torch.optim.AdamW([
        {'params': emb_params, 'lr': 7.0e-6, 'weight_decay': 1e-2},
        {'params': attn_params, 'lr': 9.0e-6, 'weight_decay': 1e-2},
        {'params': style_params, 'lr': 4.8e-5, 'weight_decay': 1e-2},
    ])

    def set_lr(step_idx):
        if step_idx < warmup_steps:
            frac = (step_idx + 1) / warmup_steps
            lrs = [7.0e-6 * frac, 9.0e-6 * frac, 4.8e-5 * frac]
        else:
            prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
            cos_w = 0.5 * (1 + math.cos(math.pi * prog))
            lrs = [
                1.0e-6 + (7.0e-6 - 1.0e-6) * cos_w,
                1.2e-6 + (9.0e-6 - 1.2e-6) * cos_w,
                5.0e-6 + (4.8e-5 - 5.0e-6) * cos_w,
            ]
        for pg, lr in zip(optimizer.param_groups, lrs):
            pg['lr'] = lr

    unit_heights, baseline_fracs = [], []
    for r in train_ds.lines:
        y, ys = 0.0, []
        for dx, dy, lift in r['seq']:
            y -= dy
            if lift < 0.5:
                ys.append(y)
        if len(ys) > 10:
            span = max(ys) - min(ys)
            if span > 1.0:
                unit_heights.append(span)
                baseline_fracs.append((float(np.percentile(ys, 78)) - min(ys)) / span)
    unit_height = float(statistics.median(unit_heights)) if unit_heights else 8.64
    baseline_frac = float(statistics.median(baseline_fracs)) if baseline_fracs else 0.728

    def build_ckpt():
        return {
            'arch': 'luhman_writer_v1',
            'state_dict': {k: v.cpu() for k, v in ema_writer.state_dict().items()},
            'styles': [s.half().cpu() for s in style_tensors[:8]],
            'cfg_scale': 1.9,
            'unit_height': unit_height,
            'steps_per_char': 16.5,
            'baseline_frac': baseline_frac,
        }

    @torch.inference_mode()
    def eval_loader(loader):
        ema_writer.eval()
        val_gen = torch.Generator(device=device).manual_seed(1234)
        losses = []
        for vs, vl, vt, vm in loader:
            vB = vs.shape[0]
            vs, vl, vt, vm = vs.to(device), vl.to(device), vt.to(device), vm.to(device)
            vst = style_tensors[0].to(device).expand(vB, -1, -1)
            denom = vm.sum().clamp_min(1.0)
            for t_val in (8, 20, 35, 50):
                vt_idx = torch.full((vB,), t_val, device=device, dtype=torch.long)
                vabar = alpha[vt_idx].reshape(vB, 1, 1)
                veps = torch.randn(vs.shape, generator=val_gen, device=device, dtype=vs.dtype)
                vnoisy = vabar.sqrt() * vs + (1.0 - vabar).sqrt() * veps
                vp_eps, vp_pl, _ = ema_writer(vnoisy, vt, vabar.sqrt(), vst)
                v_score = (((veps - vp_eps) ** 2).sum(dim=-1, keepdim=True) * vm).sum() / denom
                v_pl = (F.binary_cross_entropy(vp_pl.clamp(1e-6, 1.0 - 1e-6), vl, reduction='none') * vabar * vm).sum() / denom
                losses.append(float((v_score + v_pl).item()))
        return sum(losses) / max(1, len(losses))

    best_val = float('inf')
    best_ckpt = Path('/content/personal_stroke_denoiser_v11_best.pt')
    final_ckpt = Path('/content/personal_stroke_denoiser_v11.pt')
    step = 0
    running_loss = 0.0
    writer.train()

    while step < total_steps:
        for strokes, lifts, tokens, loss_mask in train_loader:
            if step >= total_steps:
                break
            set_lr(step)
            B = strokes.shape[0]
            strokes, lifts, tokens, loss_mask = strokes.to(device), lifts.to(device), tokens.to(device), loss_mask.to(device)
            style = random.choice(style_tensors).to(device).expand(B, -1, -1).clone()

            drop_mask = torch.rand(B, device=device) < 0.12
            if drop_mask.any():
                tokens[drop_mask, 0] = 1
                tokens[drop_mask, 1] = 1
                tokens[drop_mask, 2:] = 0
                style[drop_mask] = 0.0

            t_idx = torch.randint(0, 60, (B,), device=device)
            abar = alpha[t_idx].reshape(B, 1, 1)
            eps = torch.randn_like(strokes)
            noisy = abar.sqrt() * strokes + (1.0 - abar).sqrt() * eps

            pred_eps, pred_pl, _ = writer(noisy, tokens, abar.sqrt(), style)
            denom = loss_mask.sum().clamp_min(1.0)
            score_loss = (((eps - pred_eps) ** 2).sum(dim=-1, keepdim=True) * loss_mask).sum() / denom
            pl_loss = (F.binary_cross_entropy(pred_pl.clamp(1e-6, 1.0 - 1e-6), lifts, reduction='none') * abar * loss_mask).sum() / denom

            l2sp = 0.0
            for n, p in writer.named_parameters():
                if is_emb(n):
                    w_sp = 0.16
                elif is_attn(n):
                    w_sp = 0.11
                else:
                    w_sp = 0.025
                l2sp = l2sp + w_sp * ((p - theta0[n]) ** 2).mean()

            loss = score_loss + pl_loss + l2sp

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_writer.parameters(), writer.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            running_loss += float((score_loss + pl_loss).item())
            step += 1

            if step % 250 == 0 or step == 1:
                avg_tr = running_loss / (1 if step == 1 else 250)
                running_loss = 0.0
                val_p = eval_loader(val_prose_loader)
                val_m = eval_loader(val_math_loader)
                comp = 0.65 * val_m + 0.35 * val_p
                print(f'Step {step:4d}/{total_steps} | train={avg_tr:.4f} | val_prose={val_p:.4f} | val_math={val_m:.4f} | comp={comp:.4f}', flush=True)
                if comp < best_val and step >= 500:
                    best_val = comp
                    torch.save(build_ckpt(), best_ckpt)

            if step in (1000, 1800, total_steps):
                ema_writer.eval()
                decode_and_render_sheet(
                    ema_writer, style_tensors[0], beta, alpha, device,
                    Path(f'/content/qa_v11_step_{step}.png'), 1.9, step
                )
                print(f'  -> Saved qa_v11_step_{step}.png', flush=True)

            if step == total_steps:
                ema_writer.eval()
                torch.save(build_ckpt(), final_ckpt)
                print('  -> Saved personal_stroke_denoiser_v11.pt', flush=True)

    print('TRAINING V11 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
