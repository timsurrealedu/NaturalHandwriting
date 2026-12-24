"""Train V19 personal Luhman Writer warm-started from V18 on Timothy's Copywrite PDF dataset."""
import copy
import json
import math
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

WORK = Path('/content/train_work_v19')
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = Path('/content/train_bundle_v19.zip')
if BUNDLE.is_file():
    with zipfile.ZipFile(BUNDLE, 'r') as zf:
        zf.extractall(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from neural import CHARS, build_writer  # noqa: E402

QA_WORDS = [
    'quiz', 'jump', 'zero', 'graph', 'page', 'limit', 'Global', 'Jacobian',
    'Output', 'Uniform', 'Quantum', 'Justify', 'Yes!', 'Why?', "don't", '"Wait"',
    '3,14', '0,75', '-9,04', '2.468', 'pengujian', 'konveks', 'dx', 'x',
    'Geometry', 'Degree', '16,9!', '14,8?',
]


def set_seed(seed: int = 202619) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_pure_number(lbl: str) -> bool:
    return bool(lbl) and any(c.isdigit() for c in lbl) and all(c in '0123456789.-,?!' for c in lbl)


def _numeric_step_length(text: str, steps_mult: float = 1.0) -> int:
    tot = 8.0
    for ch in text:
        if ch in '0456789':
            tot += 22.0
        elif ch in '23':
            tot += 18.0
        elif ch == '1':
            tot += 13.0
        else:
            tot += 11.0
    return ((max(40, int(round(tot * steps_mult))) + 7) // 8) * 8


def _word_step_length(text: str, steps_mult: float = 1.0) -> int:
    if len(text) == 1:
        return 24
    tot = 20.0
    for ch in text:
        if ch in 'MWHEBRKGQ':
            tot += 21.5
        elif ch.isupper():
            tot += 19.0
        elif ch in 'mw':
            tot += 20.0
        elif ch in "iljrI1.,!'-":
            tot += 13.0
        elif ch == ' ':
            tot += 9.0
        else:
            tot += 16.0
    return ((max(32, int(round(tot * steps_mult))) + 7) // 8) * 8


class V19Dataset(Dataset):
    def __init__(self, lines_path: Path, words_path: Path, samples_per_epoch: int = 1200):
        self.lines = [json.loads(l) for l in lines_path.read_text(encoding='utf-8').splitlines() if l.strip()]
        self.words = [json.loads(l) for l in words_path.read_text(encoding='utf-8').splitlines() if l.strip()]
        self.samples_per_epoch = samples_per_epoch

        line_weights = [3.5 if r['id'].startswith('v19_line_') else 1.0 for r in self.lines]
        ltot = sum(line_weights)
        self.line_probs = [x / ltot for x in line_weights]

        weights = []
        for w in self.words:
            rid = w['id']
            lbl = w['label']
            is_syn = rid.startswith(('v8_', 'v10_', 'v11_', 'v12_', 'v13_', 'v14_', 'v15_', 'v16_', 'v17_', 'v18_', 'v19_syn_'))
            if rid.startswith('v19_word_'):
                weights.append(8.0)
            elif rid.startswith('v19_glyph_'):
                weights.append(7.0)
            elif rid.startswith('v19_syn_'):
                weights.append(5.0)
            elif rid.startswith(('v18_x_', 'v18_xword_', 'v18_eword_')):
                weights.append(5.5)
            elif rid.startswith(('v18_mine_', 'v17_var_', 'v17_num_', 'v17_tbl_')):
                weights.append(4.5)
            elif rid.startswith('v16_cb_'):
                weights.append(3.0)
            elif not is_syn and lbl.isalpha() and len(lbl) >= 4:
                weights.append(4.0)
            elif rid.startswith('v15_cw_'):
                weights.append(3.0)
            elif lbl and lbl[0].isupper():
                weights.append(2.8)
            elif _is_pure_number(lbl):
                weights.append(2.5)
            else:
                weights.append(2.0)
        tot = sum(weights)
        self.word_probs = [x / tot for x in weights]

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
                gap_x = random.uniform(2.5, 3.8)
                jump_dy_down = -base_off - (prev_end_y - prev_base_y) + random.uniform(-0.12, 0.12)
                arr[0, 0] = gap_x
                arr[0, 1] = -jump_dy_down
                arr[0, 2] = 1.0
            seq_parts.append(arr)
            labels.append(w['label'])
            prev_base_y, prev_end_y = base_off, end_dy
        return np.concatenate(seq_parts, axis=0), ' '.join(labels)

    def _augment(self, arr: np.ndarray) -> np.ndarray:
        sx = random.uniform(0.96, 1.04)
        sy = random.uniform(0.96, 1.04)
        shear = random.uniform(-0.014, 0.014)
        arr[:, 0] = arr[:, 0] * sx + shear * arr[:, 1]
        arr[:, 1] = arr[:, 1] * sy
        pen_down = arr[:, 2] < 0.5
        if pen_down.any():
            arr[pen_down, 0] += np.random.normal(0.0, 0.007, size=pen_down.sum()).astype(np.float32)
            arr[pen_down, 1] += np.random.normal(0.0, 0.007, size=pen_down.sum()).astype(np.float32)
        return arr

    def __getitem__(self, idx):
        r = random.random()
        if r < 0.50:
            i = int(np.random.choice(len(self.words), p=self.word_probs))
            w = self.words[i]
            arr = np.array(w['seq'], dtype=np.float32)
            label = w['label']
        elif r < 0.72:
            arr, label = self._stitch_words(2)
        else:
            i = int(np.random.choice(len(self.lines), p=self.line_probs))
            row = self.lines[i]
            arr = np.array(row['seq'], dtype=np.float32)
            label = row['label']
        arr = self._augment(arr)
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


def is_emb(name: str) -> bool:
    return 'text_style_encoder.emb' in name


def is_attn(name: str) -> bool:
    return any(k in name for k in ('att_layers', 'enc3', 'enc5'))


def _decode_polylines(rows):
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
    return positions


@torch.inference_mode()
def render_qa_sheet(ckpt_path: Path, out_path: Path, device: str) -> None:
    st = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    writer = build_writer()
    for name, param in writer.named_parameters():
        if name in st['state_dict']:
            param.data = torch.empty_like(st['state_dict'][name])
    writer.load_state_dict(st['state_dict'], strict=True)
    writer = writer.to(device).eval()
    styles = [s.float().to(device) for s in st['styles']]
    cfg = float(st.get('cfg_scale', 1.9))

    beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=device))
    alpha = torch.cumprod(1 - beta, 0)

    cols = 4
    cw, ch = 260, 68
    rows_n = (len(QA_WORDS) + cols - 1) // cols
    im = Image.new('RGB', (cols * cw + 20, rows_n * ch + 40), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((12, 10), 'V19 Colab GPU QA Sheet (Copywrite PDF: q/j/z/g/p/G/J/O/U/Q, punct, ID commas)', fill='#193782')

    for idx_w, word in enumerate(QA_WORDS):
        toks = [CHARS.index(c) + 2 for c in word] + [1, 1]
        is_num = _is_pure_number(word)
        length = _numeric_step_length(word) if is_num else _word_step_length(word)
        gen = torch.Generator(device=device).manual_seed(202619 + idx_w * 97)
        val = torch.randn((1, length, 2), generator=gen, device=device)
        tok_cond = torch.tensor([toks], dtype=torch.long, device=device)
        tok_uncond = torch.tensor([[1, 1] + [0] * (len(toks) - 2)], dtype=torch.long, device=device)
        st_cond = styles[idx_w % len(styles)]
        st_uncond = torch.zeros_like(st_cond)
        for step_i in range(59, -1, -1):
            sigma = alpha[step_i].sqrt().reshape(1, 1, 1)
            noise_b, lifts_b, _ = writer(
                torch.cat([val, val], dim=0),
                torch.cat([tok_cond, tok_uncond], dim=0),
                sigma.expand(2, 1, 1),
                torch.cat([st_cond, st_uncond], dim=0),
            )
            noise = noise_b[1:] + cfg * (noise_b[:1] - noise_b[1:])
            lifts = lifts_b[:1]
            next_alpha = alpha[step_i - 1] if step_i > 1 else 1.0
            val = (val - (1 - alpha[step_i]).sqrt() * noise) / (1 - beta[step_i]).sqrt()
            step_noise = torch.randn((1, length, 2), generator=gen, device=device)
            val = val + step_noise * torch.sqrt(torch.as_tensor(1 - next_alpha, device=device))
        seq = torch.cat([val, lifts], -1)[0].cpu().numpy()
        pos = _decode_polylines(seq)
        rr, cc = idx_w // cols, idx_w % cols
        x0, y0 = 10 + cc * cw, 34 + rr * ch
        pts = [p for st_p in pos for p in st_p]
        w = (max(p[0] for p in pts) - min(p[0] for p in pts)) if pts else 0.0
        h = (max(p[1] for p in pts) - min(p[1] for p in pts)) if pts else 0.0
        dr.text((x0 + 4, y0 + 2), f'{word} ({w:.1f}x{h:.1f})', fill='#35558a')
        if pts:
            minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
            miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
            sc = min((cw - 16) / max(1e-3, maxx - minx), (ch - 24) / max(1e-3, maxy - miny), 4.2)
            ox = x0 + 8 - minx * sc
            oy = y0 + 18 + (ch - 24 - (maxy - miny) * sc) * 0.5 - miny * sc
            for st_p in pos:
                dr.line([(ox + px * sc, oy + py * sc) for px, py in st_p], fill='#1e293b', width=2)

    im.save(out_path)
    print(f'Saved QA sheet: {out_path}', flush=True)


def main():
    set_seed(202619)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Training V19 on device={device}', flush=True)
    train_ds = V19Dataset(WORK / 'train_lines_v19.jsonl', WORK / 'word_bank_v19.jsonl', samples_per_epoch=1200)
    val_v19_ds = ValDataset(WORK / 'val_v19_copywrite.jsonl')
    val_v18_ds = ValDataset(WORK / 'val_v18_x_and_e.jsonl')
    val_v17_ds = ValDataset(WORK / 'val_v17_math_vars.jsonl')
    val_v16_ds = ValDataset(WORK / 'val_v16_crossbars.jsonl')
    val_v15_ds = ValDataset(WORK / 'val_v15_words.jsonl')
    val_hexi_ds = ValDataset(WORK / 'val_v14_HEXi.jsonl')
    val_words_ds = ValDataset(WORK / 'val_words_v13.jsonl')
    val_math_ds = ValDataset(WORK / 'val_math_v12.jsonl')

    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, collate_fn=collate_batch, drop_last=True)
    val_v19_loader = DataLoader(val_v19_ds, batch_size=min(24, len(val_v19_ds)), shuffle=False, collate_fn=collate_batch)
    val_v18_loader = DataLoader(val_v18_ds, batch_size=min(24, len(val_v18_ds)), shuffle=False, collate_fn=collate_batch)
    val_v17_loader = DataLoader(val_v17_ds, batch_size=min(24, len(val_v17_ds)), shuffle=False, collate_fn=collate_batch)
    val_v16_loader = DataLoader(val_v16_ds, batch_size=min(24, len(val_v16_ds)), shuffle=False, collate_fn=collate_batch)
    val_v15_loader = DataLoader(val_v15_ds, batch_size=min(24, len(val_v15_ds)), shuffle=False, collate_fn=collate_batch)
    val_hexi_loader = DataLoader(val_hexi_ds, batch_size=min(24, len(val_hexi_ds)), shuffle=False, collate_fn=collate_batch)
    val_words_loader = DataLoader(val_words_ds, batch_size=min(24, len(val_words_ds)), shuffle=False, collate_fn=collate_batch)
    val_math_loader = DataLoader(val_math_ds, batch_size=min(24, len(val_math_ds)), shuffle=False, collate_fn=collate_batch)

    v18_state = torch.load(WORK / 'personal_stroke_denoiser_v18.pt', map_location='cpu', weights_only=True)
    writer = build_writer()
    for name, param in writer.named_parameters():
        if name in v18_state['state_dict']:
            param.data = torch.empty_like(v18_state['state_dict'][name])
    writer.load_state_dict(v18_state['state_dict'], strict=True)
    writer = writer.to(device)
    style_tensors = [s.float() for s in v18_state['styles']]

    theta0 = {name: p.detach().clone() for name, p in writer.named_parameters()}
    emb_params = [p for n, p in writer.named_parameters() if is_emb(n)]
    attn_params = [p for n, p in writer.named_parameters() if not is_emb(n) and is_attn(n)]
    style_params = [p for n, p in writer.named_parameters() if not is_emb(n) and not is_attn(n)]

    beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=device))
    alpha = torch.cumprod(1 - beta, 0)
    ema_writer = copy.deepcopy(writer).eval()
    ema_writer.requires_grad_(False)
    ema_decay = 0.994

    total_steps = 2500
    warmup_steps = 150
    optimizer = torch.optim.AdamW([
        {'params': emb_params, 'lr': 8.0e-6, 'weight_decay': 0.0},
        {'params': attn_params, 'lr': 1.0e-5, 'weight_decay': 0.0},
        {'params': style_params, 'lr': 1.8e-5, 'weight_decay': 0.0},
    ])

    def set_lr(step_idx):
        if step_idx < warmup_steps:
            frac = (step_idx + 1) / warmup_steps
            lrs = [8.0e-6 * frac, 1.0e-5 * frac, 1.8e-5 * frac]
        else:
            prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
            cos_w = 0.5 * (1 + math.cos(math.pi * prog))
            lrs = [
                1.0e-6 + (8.0e-6 - 1.0e-6) * cos_w,
                1.0e-6 + (1.0e-5 - 1.0e-6) * cos_w,
                1.0e-6 + (1.8e-5 - 1.0e-6) * cos_w,
            ]
        for pg, lr in zip(optimizer.param_groups, lrs):
            pg['lr'] = lr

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

    init_19 = eval_loader(val_v19_loader)
    init_18 = eval_loader(val_v18_loader)
    init_17 = eval_loader(val_v17_loader)
    init_16 = eval_loader(val_v16_loader)
    init_15 = eval_loader(val_v15_loader)
    init_h = eval_loader(val_hexi_loader)
    init_w = eval_loader(val_words_loader)
    init_m = eval_loader(val_math_loader)
    init_comp = (
        0.30 * init_19 + 0.16 * init_18 + 0.12 * init_17 + 0.10 * init_16
        + 0.09 * init_15 + 0.08 * init_h + 0.08 * init_w + 0.07 * init_m
    )
    print(
        f'Init | v19={init_19:.4f} | v18={init_18:.4f} | v17={init_17:.4f} | v16={init_16:.4f} | '
        f'v15={init_15:.4f} | h={init_h:.4f} | w={init_w:.4f} | m={init_m:.4f} | comp={init_comp:.4f}',
        flush=True,
    )

    best_val = init_comp
    best_ckpt = Path('/content/personal_stroke_denoiser_v19_best.pt')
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
            l2sp = sum((0.12 if is_emb(n) else (0.10 if is_attn(n) else 0.035)) * ((p - theta0[n]) ** 2).mean() for n, p in writer.named_parameters() if p.numel() > 0)
            loss = score_loss + pl_loss + l2sp
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for ep, p in zip(ema_writer.parameters(), writer.parameters()):
                    ep.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
            running_loss += float((score_loss + pl_loss).item())
            step += 1

            if step % 250 == 0 or step == total_steps:
                v19_l = eval_loader(val_v19_loader)
                v18_l = eval_loader(val_v18_loader)
                v17_l = eval_loader(val_v17_loader)
                v16_l = eval_loader(val_v16_loader)
                v15_l = eval_loader(val_v15_loader)
                vh_l = eval_loader(val_hexi_loader)
                vw_l = eval_loader(val_words_loader)
                vm_l = eval_loader(val_math_loader)
                comp = (
                    0.30 * v19_l + 0.16 * v18_l + 0.12 * v17_l + 0.10 * v16_l
                    + 0.09 * v15_l + 0.08 * vh_l + 0.08 * vw_l + 0.07 * vm_l
                )
                ok = (
                    (v18_l <= init_18 + 0.0035)
                    and (v17_l <= init_17 + 0.0035)
                    and (v16_l <= init_16 + 0.0035)
                    and (v15_l <= init_15 + 0.0035)
                    and (vh_l <= init_h + 0.0035)
                    and (vw_l <= init_w + 0.0035)
                    and (vm_l <= init_m + 0.0035)
                )
                avg_tr = running_loss / 250.0
                running_loss = 0.0
                print(
                    f'Step {step:4d}/{total_steps} | tr={avg_tr:.4f} | v19={v19_l:.4f} | v18={v18_l:.4f} | '
                    f'v17={v17_l:.4f} | v16={v16_l:.4f} | v15={v15_l:.4f} | h={vh_l:.4f} | w={vw_l:.4f} | m={vm_l:.4f} | comp={comp:.4f} | ok={ok}',
                    flush=True,
                )
                if ok and comp < best_val:
                    best_val = comp
                    torch.save(
                        {
                            'arch': 'luhman_writer_v1',
                            'state_dict': {k: v.detach().cpu() for k, v in ema_writer.state_dict().items()},
                            'styles': [s.half().detach().cpu() for s in style_tensors[:8]],
                            'cfg_scale': float(v18_state.get('cfg_scale', 1.9)),
                            'unit_height': float(v18_state.get('unit_height', 8.6404)),
                            'steps_per_char': float(v18_state.get('steps_per_char', 16.5)),
                            'baseline_frac': float(v18_state.get('baseline_frac', 0.7283)),
                        },
                        best_ckpt,
                    )
                    print(f'  -> Saved new best V19 checkpoint (comp={best_val:.4f})', flush=True)
                writer.train()

    if not best_ckpt.is_file():
        print('NO_IMPROVEMENT_OVER_V18', flush=True)
        render_qa_sheet(WORK / 'personal_stroke_denoiser_v18.pt', Path('/content/qa_v19_colab.png'), device=device)
        return
    render_qa_sheet(best_ckpt, Path('/content/qa_v19_colab.png'), device=device)


if __name__ == '__main__':
    main()
