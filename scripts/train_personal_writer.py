"""Fine-tune pretrained Luhman Writer with L2-SP anchor + differential LR (Colab L4)."""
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

WORK = Path('/content/train_work')
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = Path('/content/train_bundle.zip')
if BUNDLE.is_file():
    with zipfile.ZipFile(BUNDLE, 'r') as zf:
        zf.extractall(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from neural import CHARS, load_image_encoder, load_writer  # noqa: E402

UNSEEN_TEST_LINES = [
    'Catatan kuliah hari ini berjalan lancar.',
    'Probability and statistics review session',
    'Rangkaian seri dengan R 30 ohm dan L 0.004 H.',
    'Energi yang diserap chip selama 20 menit adalah 80 J.',
    'GSLC 12 CompPhys - Timothy',
    'Ancaman terhadap Confidentiality dan Integrity.',
    'Smallest positive integer with 12 divisors is 60.',
    'Authentication confirms who you are.',
]


class VectorStrokeDataset(Dataset):
    def __init__(self, jsonl_path: Path, augment: bool = True):
        self.rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        arr = np.array(row['seq'], dtype=np.float32)
        if self.augment:
            sx = random.uniform(0.93, 1.07)
            sy = random.uniform(0.94, 1.06)
            shear = random.uniform(-0.05, 0.05)
            dx = arr[:, 0] * sx + shear * arr[:, 1]
            dy = arr[:, 1] * sy
            arr[:, 0] = dx
            arr[:, 1] = dy
            pen_down = arr[:, 2] < 0.5
            if pen_down.any():
                arr[pen_down, 0] += np.random.normal(0.0, 0.015, size=pen_down.sum()).astype(np.float32)
                arr[pen_down, 1] += np.random.normal(0.0, 0.015, size=pen_down.sum()).astype(np.float32)
        tokens = [CHARS.index(c) + 2 for c in row['label']] + [1, 1]
        return torch.from_numpy(arr), torch.tensor(tokens, dtype=torch.long)


def collate_batch(batch):
    max_s = max(x.shape[0] for x, _ in batch)
    max_c = max(t.shape[0] - 2 for _, t in batch)
    T = min(1600, ((max(max_s + 16, max_c * 16) + 7) // 8) * 8)
    max_t = max(t.shape[0] for _, t in batch)
    B = len(batch)
    strokes = torch.zeros((B, T, 2), dtype=torch.float32)
    lifts = torch.ones((B, T, 1), dtype=torch.float32)
    tokens = torch.zeros((B, max_t), dtype=torch.long)
    for i, (arr, tok) in enumerate(batch):
        n = min(T, arr.shape[0])
        strokes[i, :n] = arr[:n, :2]
        lifts[i, :n, 0] = arr[:n, 2]
        tokens[i, :tok.shape[0]] = tok
    return strokes, lifts, tokens


def prep_style_tensors(work_dir: Path, train_rows: list[dict], encoder, device, limit=16):
    seen = []
    for r in train_rows:
        if '_sp' not in r['id'] and len(r['label']) >= 25:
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
def generate_cfg(writer, text, style, beta, alpha, device, seed=42, cfg_scale=1.7):
    tokens = [CHARS.index(c) + 2 for c in text] + [1, 1]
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
        xs0 = [p[0] for p in paths[0]]
        ys0 = [p[1] for p in paths[0]]
        xs1 = [p[0] for p in paths[1]]
        if (max(xs0) - min(xs0)) < 1.0 and (max(ys0) - min(ys0)) < 1.0 and (min(xs1) - max(xs0)) > 3.5:
            return paths[1:]
    return paths


def decode_and_render_sheet(writer, style, beta, alpha, device, out_path: Path, cfg_scale: float, step: int):
    row_h = 72
    w = 1200
    h = 40 + len(UNSEEN_TEST_LINES) * row_h
    sheet = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), f'v2 Step {step} | CFG={cfg_scale:.1f} | Unseen Test Lines', fill=(25, 55, 130))
    for i, text in enumerate(UNSEEN_TEST_LINES):
        y0 = 36 + i * row_h
        draw.line([(0, y0), (w, y0)], fill=(230, 230, 230), width=1)
        draw.text((14, y0 + 4), text, fill=(30, 100, 45))
        rows = generate_cfg(writer, text, style, beta, alpha, device, seed=100 + i, cfg_scale=cfg_scale)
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
            sc = min(36.0 / max(maxy - miny, 0.5), (w - 40) / max(maxx - minx, 1.0))
            for path in paths:
                dpts = [((p[0] - minx) * sc + 16, (p[1] - miny) * sc + y0 + 24) for p in path]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
    sheet.save(out_path)


def is_attn_or_emb(name: str) -> bool:
    return any(k in name for k in ('text_style_encoder.emb', 'att_layers', 'enc3', 'enc5'))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Training v2 on device={device}', flush=True)

    train_ds = VectorStrokeDataset(WORK / 'train_strokes.jsonl', augment=True)
    val_ds = VectorStrokeDataset(WORK / 'val_strokes.jsonl', augment=False)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_batch, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=min(16, len(val_ds)), shuffle=False, collate_fn=collate_batch)
    print(f'Train={len(train_ds)}, Val={len(val_ds)}', flush=True)

    writer = load_writer(WORK / 'model_weights.h5').to(device)
    encoder = load_image_encoder(WORK / 'mobilenet_v2.h5').to(device)
    style_tensors = prep_style_tensors(WORK, train_ds.rows, encoder, device, limit=16)
    del encoder
    if device == 'cuda':
        torch.cuda.empty_cache()
    print(f'Prepared {len(style_tensors)} clean prose style conditioning tensors', flush=True)

    theta0 = {name: p.detach().clone() for name, p in writer.named_parameters()}
    attn_params = [p for n, p in writer.named_parameters() if is_attn_or_emb(n)]
    style_params = [p for n, p in writer.named_parameters() if not is_attn_or_emb(n)]

    beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=device))
    alpha = torch.cumprod(1 - beta, 0)

    ema_writer = copy.deepcopy(writer).eval()
    ema_writer.requires_grad_(False)
    ema_decay = 0.995

    total_steps = 2000
    warmup_steps = 100
    optimizer = torch.optim.AdamW([
        {'params': attn_params, 'lr': 1.5e-5, 'weight_decay': 1e-2},
        {'params': style_params, 'lr': 6.0e-5, 'weight_decay': 1e-2},
    ])

    def set_lr(step_idx):
        if step_idx < warmup_steps:
            frac = (step_idx + 1) / warmup_steps
            lrs = [1.5e-5 * frac, 6.0e-5 * frac]
        else:
            prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
            cos_w = 0.5 * (1 + math.cos(math.pi * prog))
            lrs = [2.0e-6 + (1.5e-5 - 2.0e-6) * cos_w, 6.0e-6 + (6.0e-5 - 6.0e-6) * cos_w]
        for pg, lr in zip(optimizer.param_groups, lrs):
            pg['lr'] = lr

    unit_heights, baseline_fracs = [], []
    for r in train_ds.rows:
        if '_sp' in r['id']:
            continue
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
    unit_height = float(statistics.median(unit_heights)) if unit_heights else 8.5
    baseline_frac = float(statistics.median(baseline_fracs)) if baseline_fracs else 0.71
    print(f'Calibrated unit_height={unit_height:.2f}, baseline_frac={baseline_frac:.3f}', flush=True)

    def build_ckpt():
        return {
            'arch': 'luhman_writer_v1',
            'state_dict': {k: v.cpu() for k, v in ema_writer.state_dict().items()},
            'styles': [s.half().cpu() for s in style_tensors[:8]],
            'cfg_scale': 1.7,
            'unit_height': unit_height,
            'steps_per_char': 16.5,
            'baseline_frac': baseline_frac,
        }

    def eval_val_loss():
        ema_writer.eval()
        val_gen = torch.Generator(device=device).manual_seed(1234)
        losses = []
        with torch.inference_mode():
            for vs, vl, vt in val_loader:
                vB = vs.shape[0]
                vs, vl, vt = vs.to(device), vl.to(device), vt.to(device)
                vst = style_tensors[0].to(device).expand(vB, -1, -1)
                for t_val in (8, 20, 35, 50):
                    vt_idx = torch.full((vB,), t_val, device=device, dtype=torch.long)
                    vabar = alpha[vt_idx].reshape(vB, 1, 1)
                    veps = torch.randn(vs.shape, generator=val_gen, device=device, dtype=vs.dtype)
                    vnoisy = vabar.sqrt() * vs + (1.0 - vabar).sqrt() * veps
                    vp_eps, vp_pl, _ = ema_writer(vnoisy, vt, vabar.sqrt(), vst)
                    v_score = ((veps - vp_eps) ** 2).sum(dim=-1).mean()
                    v_pl = (F.binary_cross_entropy(vp_pl.clamp(1e-6, 1.0 - 1e-6), vl, reduction='none') * vabar).mean()
                    losses.append(float((v_score + v_pl).item()))
        return sum(losses) / max(1, len(losses))

    best_val = float('inf')
    out_ckpt = Path('/content/personal_stroke_denoiser_v2.pt')
    step = 0
    running_loss = 0.0
    writer.train()

    while step < total_steps:
        for strokes, lifts, tokens in train_loader:
            if step >= total_steps:
                break
            set_lr(step)
            B = strokes.shape[0]
            strokes, lifts, tokens = strokes.to(device), lifts.to(device), tokens.to(device)
            style = random.choice(style_tensors).to(device).expand(B, -1, -1).clone()

            drop_mask = torch.rand(B, device=device) < 0.10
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
            score_loss = ((eps - pred_eps) ** 2).sum(dim=-1).mean()
            pl_loss = (F.binary_cross_entropy(pred_pl.clamp(1e-6, 1.0 - 1e-6), lifts, reduction='none') * abar).mean()

            # L2-SP anchor regularization toward pretrained theta0
            l2sp = 0.0
            for n, p in writer.named_parameters():
                w_sp = 0.10 if is_attn_or_emb(n) else 0.02
                l2sp = l2sp + w_sp * ((p - theta0[n]) ** 2).mean()

            loss = score_loss + pl_loss + l2sp

            optimizer.zero_grad()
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
                avg_val = eval_val_loss()
                print(f'Step {step:4d}/{total_steps} | train_loss={avg_tr:.4f} | val_loss={avg_val:.4f}', flush=True)
                if avg_val < best_val and step >= 500:
                    best_val = avg_val
                    torch.save(build_ckpt(), out_ckpt)
                    print(f'  -> Saved best v2 EMA checkpoint (val_loss={best_val:.4f})', flush=True)

            if step % 500 == 0:
                ema_writer.eval()
                torch.save(build_ckpt(), Path(f'/content/ckpt_v2_step_{step}.pt'))
                for cfg in (1.2, 1.7, 2.2):
                    decode_and_render_sheet(
                        ema_writer, style_tensors[0], beta, alpha, device,
                        Path(f'/content/val_v2_step_{step}_cfg_{cfg:.1f}.png'), cfg, step
                    )
                print(f'  -> Saved ckpt_v2_step_{step}.pt and rendered v2 validation sheets', flush=True)

    print('TRAINING V2 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
