"""Optional loader for Colab Pro fine-tuned personal stroke diffusion checkpoints."""
import contextlib
import math
import os
import random
from pathlib import Path

from . import ocr_verifier
from .ocr_verifier import is_all_caps_word
from .neural import CHARS, EngineUnavailable, InvalidText, build_writer


def personal_checkpoint_path(models_dir, profile_id):
    return Path(models_dir) / 'profiles' / str(profile_id) / 'personal_stroke_denoiser.pt'


def has_personal_checkpoint(models_dir, profile_id):
    try:
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            return False
    except Exception:
        return False
    return personal_checkpoint_path(models_dir, profile_id).is_file()


class PersonalStrokePen:
    """Runs a user's Colab-trained personal stroke checkpoint (Luhman Writer v1 or legacy StrokeDenoiser)."""

    def __init__(self, checkpoint_path, fast_mode=None):
        import torch
        from torch import nn

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.fast_mode = (os.environ.get('NH_FAST_MODE') == '1') if fast_mode is None else bool(fast_mode)
        self._resident = False
        self._on_device = False
        if self.device == 'cuda':
            native_bf16 = ocr_verifier._cuda_native_bf16(torch)
            self._amp_dtype = torch.bfloat16 if native_bf16 else None
            self._use_bf16 = native_bf16
        else:
            cpu_bf16 = ocr_verifier._cpu_bf16_supported(torch)
            self._amp_dtype = torch.bfloat16 if cpu_bf16 else None
            self._use_bf16 = bool(cpu_bf16)
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

        if isinstance(state, dict) and state.get('arch') == 'luhman_writer_v1':
            self.is_luhman = True
            model = build_writer()
            # Pre-size weight/bias tensors to match checkpoint shapes (build_writer uses empty(out, 0))
            for name, param in model.named_parameters():
                if name in state['state_dict']:
                    param.data = torch.empty_like(state['state_dict'][name])
            model.load_state_dict(state['state_dict'])
            self.model = model.eval()
            self.styles = [s.float() for s in state['styles']]
            self.cfg_scale = float(state.get('cfg_scale', 1.7))
            self.unit_height = float(state.get('unit_height', 9.9))
            self.steps_per_char = float(state.get('steps_per_char', 16.5))
            self.baseline_frac = float(state.get('baseline_frac', 0.727))
            self.stats = {'total': 0, 'r1_pass': 0, 'r2_pass': 0, 'r3_split_pass': 0, 'r4_pass': 0, 'fallback': []}
            return

        self.is_luhman = False
        self.unit_height = None
        self.baseline_frac = 0.72
        vocab_size = len(CHARS)
        hidden = 256
        t_steps = 60

        class StrokeDenoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.char_emb = nn.Embedding(vocab_size, hidden)
                self.step_emb = nn.Embedding(t_steps, hidden)
                self.in_proj = nn.Linear(3, hidden)
                encoder_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, batch_first=True)
                self.backbone = nn.TransformerEncoder(encoder_layer, num_layers=4)
                self.cross = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
                self.out_proj = nn.Linear(hidden, 3)

            def forward(self, noisy_strokes, t_idx, tokens):
                h = self.in_proj(noisy_strokes) + self.step_emb(t_idx)[:, None, :]
                ctx = self.char_emb(tokens)
                attn_out, _ = self.cross(h, ctx, ctx)
                return self.out_proj(self.backbone(h + attn_out))

        model = StrokeDenoiser()
        model.load_state_dict(state)
        self.model = model.eval()
        self.t_steps = t_steps

    @staticmethod
    def _decode_polylines(rows):
        import statistics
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
        if not positions:
            return [], (0.0, 0.0), 0.0, 0.0, 0.0, (0.0, 0.0)
        pts = [p for st in positions for p in st]
        ys = sorted(p[1] for p in pts)
        core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
        non_tiny = [st for st in positions if (max(p[1] for p in st) - min(p[1] for p in st)) >= 0.28 * core_h] or positions
        baseline = statistics.median(max(p[1] for p in st) for st in non_tiny)
        minx = min(p[0] for p in pts)
        maxx = max(p[0] for p in pts)
        start_pt = positions[0][0]
        end_pt = positions[-1][-1]
        return positions, start_pt, minx, maxx, baseline, end_pt

    @staticmethod
    def _strip_leading_dot_rows(rows):
        import numpy as np
        if len(rows) < 3:
            return rows
        pts = []
        x, y = 0.0, 0.0
        strokes = []
        cur_indices = []
        for idx, (dx, dy, lift) in enumerate(rows):
            x, y = x + float(dx), y - float(dy)
            if lift > 0.5:
                if cur_indices:
                    strokes.append((cur_indices, pts[:]))
                cur_indices = [idx]
                pts = [(x, y)]
            else:
                cur_indices.append(idx)
                pts.append((x, y))
        if cur_indices:
            strokes.append((cur_indices, pts[:]))
        if len(strokes) >= 2 and len(strokes[0][1]) <= 3:
            pts0 = strokes[0][1]
            pts1 = strokes[1][1]
            xs0 = [p[0] for p in pts0]
            ys0 = [p[1] for p in pts0]
            xs1 = [p[0] for p in pts1]
            if (max(xs0) - min(xs0)) < 1.0 and (max(ys0) - min(ys0)) < 1.0 and (min(xs1) - max(xs0)) > 3.5:
                drop_n = len(strokes[0][0])
                trimmed = np.array(rows[drop_n:], dtype=np.float32, copy=True)
                trimmed[0, 2] = 1.0
                return trimmed
        return rows

    @staticmethod
    def _true_baseline(positions, default_base: float, txt: str = '') -> float:
        import statistics
        if not positions or not txt:
            return default_base
        pts = [p for st in positions for p in st]
        if not pts:
            return default_base
        ys = sorted(p[1] for p in pts)
        core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
        non_tiny = [st for st in positions if (max(p[1] for p in st) - min(p[1] for p in st)) >= 0.28 * core_h] or positions
        n_desc = sum(1 for c in txt if c in 'gjpqyJ')
        if n_desc == 0:
            return default_base
        n_norm = sum(1 for c in txt if c.isalnum() and c not in 'gjpqyJ')
        if n_norm > 0 and len(non_tiny) >= 2:
            # Cluster x-overlapping strokes so multi-stroke letters (p, C, i) count as single letters.
            by_x = sorted(non_tiny, key=lambda st: min(p[0] for p in st))
            clusters = []
            for st in by_x:
                sminx, smaxx = min(p[0] for p in st), max(p[0] for p in st)
                smaxy = max(p[1] for p in st)
                if not clusters:
                    clusters.append({'minx': sminx, 'maxx': smaxx, 'maxy': smaxy})
                else:
                    prev = clusters[-1]
                    ov = min(prev['maxx'], smaxx) - max(prev['minx'], sminx)
                    if ov >= 0.30 * min(max(0.05, prev['maxx'] - prev['minx']), max(0.05, smaxx - sminx)):
                        prev['minx'] = min(prev['minx'], sminx)
                        prev['maxx'] = max(prev['maxx'], smaxx)
                        prev['maxy'] = max(prev['maxy'], smaxy)
                    else:
                        clusters.append({'minx': sminx, 'maxx': smaxx, 'maxy': smaxy})
            if len(clusters) >= 2:
                ordered = sorted(clusters, key=lambda c: c['maxy'])
                drop_k = min(len(ordered) - 1, max(1, min(n_desc, len(ordered) - 1)))
                return statistics.median(c['maxy'] for c in ordered[:-drop_k])
            ordered = sorted(non_tiny, key=lambda st: max(p[1] for p in st))
            drop_k = min(len(ordered) - 1, max(1, round(len(ordered) * n_desc / (n_norm + n_desc))))
            return statistics.median(max(p[1] for p in st) for st in ordered[:-drop_k])
        miny = min(p[1] for p in pts)
        maxy = max(p[1] for p in pts)
        return miny + 0.56 * (maxy - miny)

    @staticmethod
    def _estimate_xh(positions, txt: str = '') -> float:
        import statistics
        if not positions:
            return 0.0
        pts = [p for st in positions for p in st]
        if not pts:
            return 0.0
        ys = sorted(p[1] for p in pts)
        core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
        non_tiny = [st for st in positions if (max(p[1] for p in st) - min(p[1] for p in st)) >= 0.28 * core_h] or positions
        if txt and is_all_caps_word(txt):
            # Cluster x-overlapping strokes so multi-stroke capitals return cap height, not crossbar height.
            by_x = sorted(non_tiny, key=lambda st: min(p[0] for p in st))
            cls_c = []
            for st in by_x:
                sminx, smaxx = min(p[0] for p in st), max(p[0] for p in st)
                sminy, smaxy = min(p[1] for p in st), max(p[1] for p in st)
                if not cls_c:
                    cls_c.append({'minx': sminx, 'maxx': smaxx, 'miny': sminy, 'maxy': smaxy})
                else:
                    prev = cls_c[-1]
                    ov = min(prev['maxx'], smaxx) - max(prev['minx'], sminx)
                    if ov >= 0.30 * min(max(0.05, prev['maxx'] - prev['minx']), max(0.05, smaxx - sminx)):
                        prev['minx'] = min(prev['minx'], sminx)
                        prev['maxx'] = max(prev['maxx'], smaxx)
                        prev['miny'] = min(prev['miny'], sminy)
                        prev['maxy'] = max(prev['maxy'], smaxy)
                    else:
                        cls_c.append({'minx': sminx, 'maxx': smaxx, 'miny': sminy, 'maxy': smaxy})
            if cls_c:
                return float(statistics.median(c['maxy'] - c['miny'] for c in cls_c))
        hs = sorted(max(p[1] for p in st) - min(p[1] for p in st) for st in non_tiny)
        if not hs:
            return 0.0
        if txt:
            n_tall = sum(1 for c in txt if c.isupper() or c in 'bdfhkltgjpqy')
            n_body = sum(1 for c in txt if c.islower() and c not in 'bdfhkltgjpqy')
            if n_body > 0 and n_tall > 0:
                if len(hs) <= n_tall:
                    return 0.0
                drop_k = min(len(hs) - 1, max(1, round(len(hs) * n_tall / (n_body + n_tall))))
                return float(statistics.median(hs[:-drop_k]))
        return float(hs[min(len(hs) - 1, int(0.45 * (len(hs) - 1)))])

    @classmethod
    def _stitch_subwords(cls, left_rows, right_rows, gap: float = 0.55, left_text: str = '', right_text: str = ''):
        import statistics
        import numpy as np
        right_clean = cls._strip_leading_dot_rows(right_rows)
        l_pos, _, l_minx, lx_max, l_base, (lx_end, ly_end) = cls._decode_polylines(left_rows)
        r_pos, _, _, _, _, _ = cls._decode_polylines(right_clean)
        l_base = cls._true_baseline(l_pos, l_base, left_text)
        right_adj = np.array(right_clean, dtype=np.float32, copy=True)
        l_h = 0.0
        r_h = 0.0
        if l_pos and r_pos:
            l_h = cls._estimate_xh(l_pos, left_text)
            r_h = cls._estimate_xh(r_pos, right_text)
            if l_h < 1.2 or r_h < 1.2:
                l_hs = [max(p[1] for p in st) - min(p[1] for p in st) for st in l_pos]
                r_hs = [max(p[1] for p in st) - min(p[1] for p in st) for st in r_pos]
                l_h = statistics.median([h for h in l_hs if h > 0.4] or l_hs)
                r_h = statistics.median([h for h in r_hs if h > 0.4] or r_hs)
            if l_h >= 1.5 and r_h >= 1.5:
                ratio = r_h / l_h
                if ratio < 0.88 or ratio > 1.14:
                    sc = max(0.78, min(1.28, l_h / r_h))
                    right_adj[:, :2] *= sc
        r_pos_adj, (rx0, ry0), rx_min, _, r_base, _ = cls._decode_polylines(right_adj)
        r_base = cls._true_baseline(r_pos_adj, r_base, right_text)
        dx0 = (lx_max + gap) - rx_min - lx_end + rx0
        l_pts = [p for st in l_pos for p in st]
        r_pts = [p for st in r_pos_adj for p in st]
        l_span_y = (max(p[1] for p in l_pts) - min(p[1] for p in l_pts)) if l_pts else 0.0
        l_span_x = (lx_max - l_minx) if l_pts else 0.0
        r_span_y = (max(p[1] for p in r_pts) - min(p[1] for p in r_pts)) if r_pts else 0.0
        if l_pts and r_pts and l_span_y < 1.2 and l_span_x > 1.5 * max(l_span_y, 0.1) and r_span_y >= 2.0:
            l_mid_y = 0.5 * (min(p[1] for p in l_pts) + max(p[1] for p in l_pts))
            r_mid_y = 0.5 * (min(p[1] for p in r_pts) + max(p[1] for p in r_pts))
            dy0 = ly_end - ry0 - (l_mid_y - r_mid_y)
        else:
            dy0 = ly_end - ry0 - (l_base - r_base)
        right_adj[0, 0] = dx0
        right_adj[0, 1] = dy0
        right_adj[0, 2] = 1.0
        return np.concatenate([left_rows, right_adj], axis=0)

    @classmethod
    def _stitch_allcaps_letters(cls, parts: list[tuple[str, object]], seed: int):
        """Stitch single-capital glyphs into a uniform, level, openly spaced all-caps word."""
        import numpy as np

        rng = random.Random(seed)
        cap_h = 5.4
        target_bl = 6.0
        polys_all: list[list[tuple[float, float]]] = []
        cur_x = 0.0
        prev_ch = ''

        for idx, (ch, arr) in enumerate(parts):
            cleaned = cls._strip_leading_dot_rows(arr)
            pos, _, _, _, _, _ = cls._decode_polylines(cleaned)
            if not pos:
                return None
            pts = [p for st in pos for p in st]
            minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
            miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
            raw_h = max(0.3, maxy - miny)
            raw_w = max(0.2, maxx - minx)
            if ch == 'J':
                tgt_h = cap_h * 1.18 * rng.uniform(0.97, 1.03)
                sc = tgt_h / raw_h
                ch_base_y = miny + 0.68 * raw_h
            else:
                tgt_h = cap_h * rng.uniform(0.96, 1.04)
                sc = tgt_h / raw_h
                ch_base_y = maxy
            if idx > 0:
                near_i = (ch == 'I' or prev_ch == 'I')
                cur_x += cap_h * rng.uniform(0.21, 0.26) if near_i else cap_h * rng.uniform(0.17, 0.22)
            max_asp = 1.10 if ch in 'MW' else (0.98 if ch in 'AGOQTXZ' else 0.88)
            raw_asp = raw_w / raw_h
            sc_x = sc * max(0.72, max_asp / raw_asp) if raw_asp > max_asp else sc
            slant = rng.uniform(-0.014, 0.014)
            for st in pos:
                polys_all.append([
                    (cur_x + (px - minx) * sc_x + slant * (target_bl - (target_bl + (py - ch_base_y) * sc)),
                     target_bl + (py - ch_base_y) * sc)
                    for px, py in st
                ])
            cur_x += raw_w * sc_x
            prev_ch = ch

        rows = []
        px_prev, py_prev = 0.0, 0.0
        for st in polys_all:
            for i_p, (nx, ny) in enumerate(st):
                rows.append([nx - px_prev, -(ny - py_prev), 1.0 if i_p == 0 else 0.0])
                px_prev, py_prev = nx, ny
        return np.array(rows, dtype=np.float32) if len(rows) >= 4 else None

    @staticmethod
    def _split_point(text: str) -> tuple[str, str]:
        if '.' in text:
            dot_idx = text.index('.')
            if 1 <= dot_idx <= len(text) - 2:
                return text[:dot_idx], text[dot_idx:]
        if len(text) == 3:
            return text[:2], text[2:]
        mid = len(text) // 2
        return text[:mid], text[mid:]

    @staticmethod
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
                tot += 10.0
        length = max(40, int(round(tot * steps_mult)))
        return ((length + 7) // 8) * 8

    @staticmethod
    def _word_step_length(text: str, steps_mult: float = 1.0) -> int:
        if is_all_caps_word(text):
            tot = 22.0
            for ch in text:
                if ch in 'MWHEBRKGQ':
                    tot += 25.0
                elif ch == 'I':
                    tot += 15.5
                elif ch.isupper():
                    tot += 22.5
                else:
                    tot += 16.0
            length = max(40, int(round(tot * steps_mult)))
            return ((length + 7) // 8) * 8
        tot = 20.0
        for idx_c, ch in enumerate(text):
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
            if idx_c > 0 and ch.lower() == text[idx_c - 1].lower() and ch.isalpha():
                tot += 8.0
        length = max(32, int(round(tot * steps_mult)))
        return ((length + 7) // 8) * 8

    def _sample_batch(self, text, seeds, cfg_scale=None, steps_mult=1.0, cancel=None, progress=None, style_index=None):
        import numpy as np
        torch = self.torch
        tokens = [CHARS.index(char) + 2 for char in text] + [1, 1]
        is_num_multi = len(text) >= 2 and any(c.isdigit() for c in text) and all(c in '0123456789.-,' for c in text)
        if len(text) == 1:
            length = 24 if steps_mult <= 1.0 else 32
        elif is_num_multi:
            length = self._numeric_step_length(text, steps_mult)
        else:
            length = self._word_step_length(text, steps_mult)
        B = len(seeds)
        gens = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        val = torch.cat([torch.randn((1, length, 2), generator=g, device=self.device) for g in gens], dim=0)
        beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=self.device))
        alpha = torch.cumprod(1 - beta, 0)
        idx = 0 if not self.styles else ((style_index if style_index is not None else int(seeds[0])) % len(self.styles))
        st_cond = self.styles[idx].to(self.device).expand(B, -1, -1)
        tok_cond = torch.tensor([tokens] * B, dtype=torch.long, device=self.device)
        cfg = self.cfg_scale if cfg_scale is None else float(cfg_scale)
        if cfg > 1.0:
            tok_uncond = torch.tensor([[1, 1] + [0] * (len(tokens) - 2)] * B, dtype=torch.long, device=self.device)
            st_uncond = torch.zeros_like(st_cond)

        with torch.inference_mode(), self._autocast_ctx():
            last_att = None
            for step_i in range(59, -1, -1):
                if cancel and cancel():
                    raise InterruptedError('Generation canceled.')
                sigma = alpha[step_i].sqrt().reshape(1, 1, 1)
                if cfg > 1.0:
                    noise_both, lifts_both, att_both = self.model(
                        torch.cat([val, val], dim=0),
                        torch.cat([tok_cond, tok_uncond], dim=0),
                        sigma.expand(2 * B, 1, 1),
                        torch.cat([st_cond, st_uncond], dim=0),
                    )
                    eps_c, eps_u = noise_both[:B].float(), noise_both[B:].float()
                    noise = eps_u + cfg * (eps_c - eps_u)
                    lifts = lifts_both[:B].float()
                    last_att = att_both[:B].float()
                else:
                    noise, lifts, last_att = self.model(val, tok_cond, sigma.expand(B, 1, 1), st_cond)
                    noise, lifts, last_att = noise.float(), lifts.float(), last_att.float()
                next_alpha = alpha[step_i - 1] if step_i > 1 else 1.0
                val = (val - (1 - alpha[step_i]).sqrt() * noise) / (1 - beta[step_i]).sqrt()
                step_noise = torch.cat([torch.randn((1, length, 2), generator=g, device=self.device) for g in gens], dim=0)
                val = val + step_noise * torch.sqrt(torch.as_tensor(1 - next_alpha, device=self.device))
                if progress:
                    progress((60 - step_i) / 60)
            results = torch.cat([val, lifts], -1).cpu().numpy()
            if not torch.isfinite(val).all():
                raise EngineUnavailable('The personal stroke checkpoint returned invalid strokes. Try regenerating this block.')

            out = []
            for b in range(B):
                res = results[b]
                att = last_att[b, :, :, :len(text)].mean(dim=0)
                col_max = att.max(dim=0).values
                min_peak = float(col_max.min())
                col_sum = att.sum(dim=0)
                pos = torch.arange(att.shape[0], device=att.device, dtype=torch.float32)[:, None]
                com = (att * pos).sum(dim=0) / (col_sum + 1e-6)
                mono = float(((com[1:] - com[:-1]) > -0.25).float().mean()) if len(text) > 1 else 1.0
                max_share = float((col_sum / (col_sum.mean() + 1e-6)).max())
                act_ppc = float((np.hypot(res[:, 0], res[:, 1]) > 0.08).sum()) / max(1, len(text))
                score = 2.2 * min_peak + 1.5 * mono - 0.14 * abs(act_ppc - 12.0) - 0.45 * max(0.0, max_share - 2.2)
                passed_fast = (min_peak >= 0.34 and mono >= 0.99 and 9.0 <= act_ppc <= 15.5 and max_share <= 2.2)
                out.append((res, score, passed_fast))
            return out

    def _ensure_on_device(self):
        if not getattr(self, '_on_device', False):
            self.model.to(self.device)
            self._on_device = True

    def pin_to_device(self):
        """Keep model weights resident on self.device across multiple word calls."""
        self._resident = True
        self._ensure_on_device()

    def release_device(self):
        """Unpin model weights and return them to CPU, releasing CUDA cache once."""
        self._resident = False
        if getattr(self, '_on_device', False):
            self.model.to('cpu')
            self._on_device = False
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()

    def _write_luhman(self, text, seed, cancel=None, progress=None, style_index=None, _depth=0):
        import statistics
        if any(char not in CHARS for char in text):
            raise InvalidText('This text contains symbols outside the handwriting checkpoint. Put mathematical notation in an equation block.')
        if not 1 <= len(text) <= 110:
            raise InvalidText('Each handwriting run must contain between 1 and 110 characters.')
        if _depth == 0:
            self.stats['total'] += 1
            self._ensure_on_device()
        self._last_write_passed = False
        try:
            if text == '-':
                import numpy as np
                dash_seeds = [seed, seed + 1009, seed + 2017, seed + 3037, seed + 4051, seed + 5077, seed + 6089, seed + 7103]
                cands_dash = self._sample_batch('-', dash_seeds, cfg_scale=2.2, steps_mult=1.0, cancel=cancel, progress=progress, style_index=style_index)
                best_dash, best_dash_pos, best_dash_sc = cands_dash[0][0], None, -1e9
                for rows, _, _ in cands_dash:
                    cleaned = self._strip_leading_dot_rows(rows)
                    pos, _, minx, maxx, _, _ = self._decode_polylines(cleaned)
                    if not pos:
                        continue
                    pts = [p for st in pos for p in st]
                    raw_w = maxx - minx
                    raw_h = max(0.05, max(p[1] for p in pts) - min(p[1] for p in pts))
                    aspect = raw_w / raw_h
                    is_clean = (len(pos) == 1 and aspect >= 2.2 and 1.2 <= raw_w <= 6.5)
                    sc = (100.0 if is_clean else 0.0) + aspect - 2.0 * abs(len(pos) - 1) - (0.0 if 1.2 <= raw_w <= 6.5 else 3.0)
                    if sc > best_dash_sc:
                        best_dash, best_dash_pos, best_dash_sc = cleaned, pos, sc
                if best_dash_pos and len(best_dash_pos) > 1:
                    horiz = max(
                        best_dash_pos,
                        key=lambda st: (max(p[0] for p in st) - min(p[0] for p in st)) / (max(p[1] for p in st) - min(p[1] for p in st) + 0.1),
                    )
                    re_rows = []
                    px, py = 0.0, 0.0
                    for idx_p, (nx, ny) in enumerate(horiz):
                        re_rows.append([nx - px, -(ny - py), 1.0 if idx_p == 0 else 0.0])
                        px, py = nx, ny
                    return np.array(re_rows, dtype=np.float32)
                return best_dash

            use_ocr = ocr_verifier.is_available() and not (len(text) == 1 and not text.isalnum())
            if not use_ocr:
                cands = self._sample_batch(text, [seed, seed + 1009, seed + 2017], cancel=cancel, progress=progress, style_index=style_index)
                return max(cands, key=lambda c: c[1])[0]

            verifier = ocr_verifier.get_verifier()
            base_idx = 0 if not self.styles else ((style_index if style_index is not None else seed) % len(self.styles))

            def _rank(attn_score, ver):
                return (
                    (12.0 if ver.get('clean_pass') else (8.0 if ver['passed'] else 0.0))
                    + (2.0 if ver['exact_case'] else 0.0)
                    + 1.8 * ver['mean_conf']
                    + 3.0 * ver['min_conf']
                    + 1.5 * ver.get('nar_sim', ver['edit_sim'])
                    + 3.0 * ver['edit_sim']
                    + 1.55 * ver.get('neatness', 0.0)
                    + 0.30 * attn_score
                )

            fast_mode = bool(getattr(self, 'fast_mode', False))
            if len(text) == 1:
                best_rows, best_ver, best_rank = None, None, -1e9
                passing_any = []
                single_cfgs = [
                    (0, 2.1, 1.0, 0),
                    (1, 2.2, 1.0, 8111),
                    (2, 2.3, 1.5, 16273),
                    (3, 2.35, 1.0, 24391),
                    (4, 2.4, 1.5, 32507),
                    (5, 2.45, 1.0, 40627),
                    (6, 1.9, 1.0, 48751),
                    (7, 2.0, 1.0, 56873),
                ]
                if fast_mode:
                    single_cfgs = single_cfgs[:4]
                early_k = 1 if fast_mode else 2
                for step_k, (offset, s_cfg, s_mult, s_base) in enumerate(single_cfgs):
                    s_idx = (base_idx + offset) % max(1, len(self.styles))
                    s_seeds = [seed + s_base + j * 1009 for j in range(8)]
                    cands_s = self._sample_batch(text, s_seeds, cfg_scale=s_cfg, steps_mult=s_mult, cancel=cancel, progress=progress, style_index=s_idx)
                    vers_s = verifier.verify_batch([c[0] for c in cands_s], text)
                    passing_clean = []
                    for (rows, attn_sc, _), ver in zip(cands_s, vers_s):
                        rk = _rank(attn_sc, ver)
                        if rk > best_rank:
                            best_rows, best_ver, best_rank = rows, ver, rk
                        if ver['passed']:
                            passing_any.append((rk, step_k, rows))
                            if ver.get('clean_pass'):
                                passing_clean.append((rk, rows))
                    if passing_clean:
                        if _depth == 0:
                            self.stats['r1_pass' if step_k == 0 else 'r2_pass'] += 1
                        self._last_write_passed = True
                        return max(passing_clean, key=lambda t: t[0])[1]
                    if step_k >= early_k and passing_any:
                        _, best_k, best_any_rows = max(passing_any, key=lambda t: t[0])
                        if _depth == 0:
                            self.stats['r1_pass' if best_k == 0 else 'r2_pass'] += 1
                        self._last_write_passed = True
                        return best_any_rows
                if passing_any:
                    _, best_k, best_any_rows = max(passing_any, key=lambda t: t[0])
                    if _depth == 0:
                        self.stats['r1_pass' if best_k == 0 else 'r2_pass'] += 1
                    self._last_write_passed = True
                    return best_any_rows
                if text == '1' and best_ver is not None and best_ver['pred'] in ('11', 'll', 'II'):
                    import numpy as np
                    cleaned_1 = self._strip_leading_dot_rows(best_rows)
                    pos1, _, _, _, _, _ = self._decode_polylines(cleaned_1)
                    if len(pos1) == 2:
                        vert = max(
                            pos1,
                            key=lambda st: (max(p[1] for p in st) - min(p[1] for p in st)) / (max(p[0] for p in st) - min(p[0] for p in st) + 0.1),
                        )
                        re_rows = []
                        px, py = 0.0, 0.0
                        for idx_p, (nx, ny) in enumerate(vert):
                            re_rows.append([nx - px, -(ny - py), 1.0 if idx_p == 0 else 0.0])
                            px, py = nx, ny
                        return np.array(re_rows, dtype=np.float32)
                if _depth == 0:
                    self.stats['fallback'].append((text, best_ver['pred'], round(best_ver['mean_conf'], 3)))
                return best_rows

            # Round 1: B=4 parallel candidates
            cands1 = self._sample_batch(
                text, [seed + j * 1009 for j in range(4)],
                cfg_scale=self.cfg_scale, steps_mult=1.0, cancel=cancel, progress=progress, style_index=base_idx,
            )
            vers1 = verifier.verify_batch([c[0] for c in cands1], text)
            best_rows, best_ver, best_rank = cands1[0][0], vers1[0], _rank(cands1[0][1], vers1[0])
            passing_all = []
            for (rows, attn_sc, _), ver in zip(cands1, vers1):
                rk = _rank(attn_sc, ver)
                if rk > best_rank:
                    best_rows, best_ver, best_rank = rows, ver, rk
                if ver['passed']:
                    passing_all.append((rk, ver, rows))
            is_num_text = len(text) >= 2 and any(c.isdigit() for c in text) and all(c in '0123456789.-,' for c in text)
            is_caps_text = not is_num_text and is_all_caps_word(text)
            is_single_cap = len(text) == 1 and text.isupper()
            strict_clean = is_num_text or is_caps_text or is_single_cap
            clean1 = [t for t in passing_all if t[1].get('clean_pass')]
            if clean1:
                if _depth == 0:
                    self.stats['r1_pass'] += 1
                self._last_write_passed = True
                return max(clean1, key=lambda t: t[0])[2]
            if fast_mode and not strict_clean and passing_all:
                best_p_rk, best_p_ver, best_p_rows = max(passing_all, key=lambda t: t[0])
                if best_p_ver.get('neatness', 0.0) >= -1.35:
                    if _depth == 0:
                        self.stats['r1_pass'] += 1
                    self._last_write_passed = True
                    return best_p_rows

            tried_allcaps_stitch = False

            def _try_allcaps_stitch():
                nonlocal best_rows, best_ver, best_rank, tried_allcaps_stitch
                if tried_allcaps_stitch:
                    return None, False
                tried_allcaps_stitch = True
                best_st = None
                for attempt_off in (52103, 52103 + 17011):
                    parts = [None] * len(text)
                    batch_misses = []
                    if len(text) >= 2 and self.device == 'cuda':
                        ch_items = [
                            (ch, [seed + attempt_off + ch_i * 1307 + j * 1009 for j in range(4)])
                            for ch_i, ch in enumerate(text)
                        ]
                        ch_style = (base_idx + (0 if attempt_off == 52103 else 1)) % max(1, len(self.styles))
                        grouped_ch = self._sample_multi_word_batch(
                            ch_items, cfg_scale=min(2.35, self.cfg_scale + 0.3), style_index=ch_style, cancel=cancel,
                        )
                        for ch_i, ch in enumerate(text):
                            cands_ch = grouped_ch[ch_i]
                            vers_ch = verifier.verify_batch([c[0] for c in cands_ch], ch)
                            clean_ch = [(_rank(a, v), r) for (r, a, _), v in zip(cands_ch, vers_ch) if v.get('clean_pass')]
                            if clean_ch:
                                parts[ch_i] = (ch, max(clean_ch, key=lambda t: t[0])[1])
                            else:
                                batch_misses.append(ch_i)
                    else:
                        batch_misses = list(range(len(text)))
                    for ch_i in batch_misses:
                        ch = text[ch_i]
                        ch_style = (base_idx + ch_i + (0 if attempt_off == 52103 else 1)) % max(1, len(self.styles))
                        ch_rows = self._write_luhman(
                            ch, seed + attempt_off + ch_i * 1307, cancel=cancel, progress=None,
                            style_index=ch_style, _depth=1,
                        )
                        parts[ch_i] = (ch, ch_rows)
                    stitched = self._stitch_allcaps_letters(parts, seed=seed + attempt_off)
                    if stitched is None:
                        continue
                    st_ver = verifier.verify_batch([stitched], text)[0]
                    st_rk = _rank(0.0, st_ver)
                    if st_ver.get('clean_pass'):
                        return stitched, True
                    if st_ver['passed'] and st_ver.get('neatness', -5.0) >= -1.20 and (best_st is None or st_rk > best_st[0]):
                        best_st = (st_rk, stitched)
                    if st_rk > best_rank:
                        best_rows, best_ver, best_rank = stitched, st_ver, st_rk
                if best_st is not None:
                    return best_st[1], True
                return None, False

            if is_caps_text and _depth == 0 and len(text) >= 4 and fast_mode:
                st_rows, st_ok = _try_allcaps_stitch()
                if st_ok:
                    self.stats['r3_split_pass'] += 1
                    self._last_write_passed = True
                    return st_rows

            # Round 2: B=4 adaptive steps_mult + sharper CFG + shifted style anchor
            pred_lens = [len(v['pred']) for v in vers1 if v['pred']]
            med_len = statistics.median(pred_lens) if pred_lens else len(text)
            if med_len < len(text):
                steps_mult = 1.12
            elif med_len > len(text):
                steps_mult = 0.90
            else:
                steps_mult = 1.04
            alt_style = (base_idx + 1) % max(1, len(self.styles))
            cands2 = self._sample_batch(
                text, [seed + 6053 + j * 1009 for j in range(4)],
                cfg_scale=min(2.4, self.cfg_scale + 0.35), steps_mult=steps_mult, cancel=cancel, progress=progress, style_index=alt_style,
            )
            vers2 = verifier.verify_batch([c[0] for c in cands2], text)
            for (rows, attn_sc, _), ver in zip(cands2, vers2):
                rk = _rank(attn_sc, ver)
                if rk > best_rank:
                    best_rows, best_ver, best_rank = rows, ver, rk
                if ver['passed']:
                    passing_all.append((rk, ver, rows))
            clean_after_r2 = [t for t in passing_all if t[1].get('clean_pass')]
            if is_caps_text and _depth == 0 and len(text) >= 4 and not clean_after_r2:
                st_rows, st_ok = _try_allcaps_stitch()
                if st_ok:
                    self.stats['r3_split_pass'] += 1
                    self._last_write_passed = True
                    return st_rows
            if _depth > 0:
                sweep_cfgs = [(2, 2.15, 1.08 if is_num_text else 1.0, 8111)]
            else:
                base_sweeps = [
                    (2, 2.15, 1.12 if is_num_text else 1.0, 8111),
                    (3, 2.30, 1.18 if is_num_text else 1.10, 12197),
                    (4, 2.35, 1.06 if is_num_text else 0.94, 16273),
                    (5, 2.45, 1.12 if is_num_text else 1.05, 20353),
                ]
                if strict_clean:
                    sweep_cfgs = base_sweeps[:2] if fast_mode else base_sweeps
                else:
                    # Cap Round 2b sweeps for prose (e.g. long Indonesian words) to avoid spending 15-20s on one word
                    sweep_cfgs = base_sweeps[:1] if fast_mode else base_sweeps[:2]
            if passing_all:
                clean_all = [t for t in passing_all if t[1].get('clean_pass')]
                good_prose = [t for t in passing_all if t[1].get('neatness', 0.0) >= -1.35]
                best_pass_neat = max(passing_all, key=lambda t: t[0])[1].get('neatness', 0.0)
                if not strict_clean and not clean_all and best_pass_neat < -0.95 and _depth == 0:
                    for offset, sw_cfg, sw_mult, s_base in sweep_cfgs[:2]:
                        sw_style = (base_idx + offset) % max(1, len(self.styles))
                        cands_sw = self._sample_batch(
                            text, [seed + s_base, seed + s_base + 1009, seed + s_base + 2017],
                            cfg_scale=sw_cfg, steps_mult=sw_mult, cancel=cancel, progress=progress, style_index=sw_style,
                        )
                        vers_sw = verifier.verify_batch([c[0] for c in cands_sw], text)
                        for (rows, attn_sc, _), ver in zip(cands_sw, vers_sw):
                            rk = _rank(attn_sc, ver)
                            if rk > best_rank:
                                best_rows, best_ver, best_rank = rows, ver, rk
                            if ver['passed']:
                                passing_all.append((rk, ver, rows))
                        clean_all = [t for t in passing_all if t[1].get('clean_pass')]
                        good_prose = [t for t in passing_all if t[1].get('neatness', 0.0) >= -1.35]
                        if clean_all:
                            break
                if clean_all or (not strict_clean and good_prose):
                    if _depth == 0:
                        self.stats['r2_pass' if clean_all or not any(v['passed'] for v in vers1) else 'r1_pass'] += 1
                    self._last_write_passed = True
                    return max(clean_all or good_prose, key=lambda t: t[0])[2]

            # Round 2b: Style sweep over additional style anchors before splitting
            for offset, sw_cfg, sw_mult, s_base in sweep_cfgs:
                sw_style = (base_idx + offset) % max(1, len(self.styles))
                cands_sw = self._sample_batch(
                    text, [seed + s_base, seed + s_base + 1009, seed + s_base + 2017],
                    cfg_scale=sw_cfg, steps_mult=sw_mult, cancel=cancel, progress=progress, style_index=sw_style,
                )
                vers_sw = verifier.verify_batch([c[0] for c in cands_sw], text)
                passing_sw = []
                for (rows, attn_sc, _), ver in zip(cands_sw, vers_sw):
                    rk = _rank(attn_sc, ver)
                    if rk > best_rank:
                        best_rows, best_ver, best_rank = rows, ver, rk
                    if ver['passed']:
                        passing_sw.append((rk, ver, rows))
                        passing_all.append((rk, ver, rows))
                clean_sw = [t for t in passing_sw if t[1].get('clean_pass')]
                good_sw = [t for t in passing_sw if t[1].get('neatness', 0.0) >= -1.35]
                if clean_sw or (good_sw and not strict_clean):
                    if _depth == 0:
                        self.stats['r2_pass'] += 1
                    self._last_write_passed = True
                    return max(clean_sw or good_sw, key=lambda t: t[0])[2]

            # Round 3: Smarter neural subword splitting for words >= 3 chars or 2-char num/sym without spaces
            best_verified_stitch = None

            def _seam_gap(left_t: str, right_t: str, base_gap: float) -> float:
                if left_t and right_t:
                    a, b = left_t[-1].lower(), right_t[0].lower()
                    if a == b or (a in 'ilj' and b in 'ilj'):
                        return max(base_gap, 0.78)
                return base_gap

            def _record_verified_stitch(rows_s, ver_s):
                nonlocal best_verified_stitch
                rk_s = _rank(0.0, ver_s)
                if best_verified_stitch is None or rk_s > best_verified_stitch[0]:
                    best_verified_stitch = (rk_s, rows_s, ver_s)

            can_split_2 = (len(text) == 2 and any(c.isdigit() or c.isupper() for c in text))
            if (len(text) >= 3 or can_split_2) and ' ' not in text and _depth < 2:
                dig_gap = 1.05 if is_num_text else (0.85 if is_caps_text else 0.55)
                dot_gap = 0.65 if is_num_text else 0.45
                neg_gap = 0.85 if is_num_text else 0.30
                split_candidates = []
                if len(text) == 2:
                    split_candidates.append((text[0], text[1], 1.05 if is_num_text else 0.62))
                elif ('.' in text and 1 <= text.index('.') <= len(text) - 2) or (',' in text and 1 <= text.index(',') <= len(text) - 2):
                    sep_idx = text.index(',') if (',' in text and 1 <= text.index(',') <= len(text) - 2 and is_num_text) else (text.index('.') if ('.' in text and 1 <= text.index('.') <= len(text) - 2) else text.index(','))
                    split_candidates.append((text[:sep_idx], text[sep_idx:], dot_gap))
                    split_candidates.append((text[:sep_idx + 1], text[sep_idx + 1:], dot_gap))
                    if len(text) >= sep_idx + 3:
                        split_candidates.append((text[:sep_idx + 2], text[sep_idx + 2:], dig_gap))
                    if len(text) >= 4:
                        split_candidates.append((text[:-1], text[-1:], dig_gap))
                    if text.startswith('-'):
                        split_candidates.append(('-', text[1:], neg_gap))
                elif len(text) == 3:
                    split_candidates.append((text[:2], text[2:], _seam_gap(text[:2], text[2:], dig_gap)))
                    split_candidates.append((text[:1], text[1:], _seam_gap(text[:1], text[1:], dig_gap)))
                else:
                    for k_dup in range(len(text) - 1):
                        if text[k_dup].isalpha() and text[k_dup].lower() == text[k_dup + 1].lower():
                            l_d, r_d = text[:k_dup + 1], text[k_dup + 1:]
                            if l_d and r_d:
                                split_candidates.append((l_d, r_d, _seam_gap(l_d, r_d, dig_gap)))
                    mid = len(text) // 2
                    split_candidates.append((text[:mid], text[mid:], _seam_gap(text[:mid], text[mid:], dig_gap)))
                    if len(text) >= 5:
                        split_candidates.append((text[:mid + 1], text[mid + 1:], _seam_gap(text[:mid + 1], text[mid + 1:], dig_gap)))
                    elif len(text) == 4:
                        split_candidates.append((text[:3], text[3:], _seam_gap(text[:3], text[3:], 0.50 if text.isupper() else dig_gap)))
                    if len(text) >= 6 and not fast_mode:
                        split_candidates.append((text[:mid - 1], text[mid - 1:], _seam_gap(text[:mid - 1], text[mid - 1:], dig_gap)))

                seen_splits = set()
                dedup_splits = []
                for sc in split_candidates:
                    key = (sc[0], sc[1])
                    if key not in seen_splits:
                        seen_splits.add(key)
                        dedup_splits.append(sc)
                split_candidates = dedup_splits

                for sp_i, (l_txt, r_txt, gap_sp) in enumerate(split_candidates):
                    l_rows = self._write_luhman(l_txt, seed + 24509 + sp_i * 2003, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    l_ok = bool(getattr(self, '_last_write_passed', False))
                    r_rows = self._write_luhman(r_txt, seed + 25523 + sp_i * 2003, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    r_ok = bool(getattr(self, '_last_write_passed', False))
                    joined = self._stitch_subwords(l_rows, r_rows, gap=gap_sp, left_text=l_txt, right_text=r_txt)
                    j_ver = verifier.verify_batch([joined], text)[0]
                    j_rk = _rank(0.0, j_ver)
                    if (j_ver.get('clean_pass') if is_caps_text else (j_ver['passed'] and j_ver.get('neatness', 0.0) >= -1.35)):
                        if _depth == 0:
                            self.stats['r3_split_pass'] += 1
                        self._last_write_passed = True
                        return joined
                    if j_ver['passed']:
                        passing_all.append((j_rk, j_ver, joined))
                    if l_ok and r_ok:
                        _record_verified_stitch(joined, j_ver)
                    if (j_rk > best_rank) if is_caps_text else (j_ver['edit_sim'] >= best_ver['edit_sim'] + 0.10):
                        best_rows, best_ver, best_rank = joined, j_ver, max(best_rank, j_rk)

                if len(text) >= 5 and _depth == 0:
                    dup_k = next(
                        (k for k in range(len(text) - 1) if text[k].isalpha() and text[k].lower() == text[k + 1].lower()),
                        None,
                    )
                    if len(text) == 5 and dup_k is not None and 1 <= dup_k <= 3:
                        parts = (text[:dup_k + 1], text[dup_k + 1:dup_k + 2], text[dup_k + 2:])
                    elif len(text) == 5:
                        parts = (text[:2], text[2:4], text[4:])
                    else:
                        i1, i2 = len(text) // 3, (2 * len(text)) // 3
                        parts = (text[:i1], text[i1:i2], text[i2:])
                    if all(parts):
                        r1 = self._write_luhman(parts[0], seed + 30103, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        ok1 = bool(getattr(self, '_last_write_passed', False))
                        r2 = self._write_luhman(parts[1], seed + 31121, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        ok2 = bool(getattr(self, '_last_write_passed', False))
                        r3 = self._write_luhman(parts[2], seed + 32141, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        ok3 = bool(getattr(self, '_last_write_passed', False))
                        g12 = _seam_gap(parts[0], parts[1], 0.55)
                        g23 = _seam_gap(parts[1], parts[2], 0.55)
                        joined3 = self._stitch_subwords(
                            self._stitch_subwords(r1, r2, gap=g12, left_text=parts[0], right_text=parts[1]),
                            r3, gap=g23, left_text=parts[0] + parts[1], right_text=parts[2],
                        )
                        j3_ver = verifier.verify_batch([joined3], text)[0]
                        j3_rk = _rank(0.0, j3_ver)
                        if (j3_ver.get('clean_pass') if is_caps_text else (j3_ver['passed'] and j3_ver.get('neatness', 0.0) >= -1.35)):
                            if _depth == 0:
                                self.stats['r3_split_pass'] += 1
                            self._last_write_passed = True
                            return joined3
                        if j3_ver['passed']:
                            passing_all.append((j3_rk, j3_ver, joined3))
                        if ok1 and ok2 and ok3:
                            _record_verified_stitch(joined3, j3_ver)
                        if (j3_rk > best_rank) if is_caps_text else (j3_ver['edit_sim'] >= best_ver['edit_sim'] + 0.10):
                            best_rows, best_ver, best_rank = joined3, j3_ver, max(best_rank, j3_rk)

                # Verified single-capital stitched fallback for all-caps words when chunk splits fail clean_pass
                if is_caps_text and _depth == 0 and len(text) >= 2:
                    st_rows, st_ok = _try_allcaps_stitch()
                    if st_ok:
                        self.stats['r3_split_pass'] += 1
                        self._last_write_passed = True
                        return st_rows
                if len(text) >= 9 and _depth == 0:
                    cuts = [0, len(text) // 4, len(text) // 2, (3 * len(text)) // 4, len(text)]
                    chunks4 = [text[cuts[k]:cuts[k + 1]] for k in range(4)]
                    acc4 = self._write_luhman(chunks4[0], seed + 36107, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    all4_ok = bool(getattr(self, '_last_write_passed', False))
                    for ck_i, ck in enumerate(chunks4[1:], start=1):
                        nxt4 = self._write_luhman(ck, seed + 36107 + ck_i * 1009, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        all4_ok = all4_ok and bool(getattr(self, '_last_write_passed', False))
                        prev_ck = ''.join(chunks4[:ck_i])
                        acc4 = self._stitch_subwords(acc4, nxt4, gap=_seam_gap(prev_ck, ck, 0.55), left_text=prev_ck, right_text=ck)
                    j4_ver = verifier.verify_batch([acc4], text)[0]
                    if j4_ver['passed']:
                        self.stats['r3_split_pass'] += 1
                        self._last_write_passed = True
                        return acc4
                    if all4_ok:
                        _record_verified_stitch(acc4, j4_ver)
                    if j4_ver['edit_sim'] >= best_ver['edit_sim'] + 0.10:
                        best_rows, best_ver = acc4, j4_ver
                    if best_ver['pred'] == text[:-1] and len(text) >= 6:
                        tail_rows = self._write_luhman(text[-1], seed + 44111, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        joined_tail = self._stitch_subwords(best_rows, tail_rows, gap=_seam_gap(text[:-1], text[-1], 0.42), left_text=text[:-1], right_text=text[-1])
                        jt_ver = verifier.verify_batch([joined_tail], text)[0]
                        if jt_ver['passed']:
                            self.stats['r3_split_pass'] += 1
                            self._last_write_passed = True
                            return joined_tail
                        if jt_ver['edit_sim'] >= best_ver['edit_sim'] + 0.05:
                            best_rows, best_ver = joined_tail, jt_ver
                    elif not fast_mode:
                        acc4_b = self._write_luhman(chunks4[0], seed + 48121, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        all4b_ok = bool(getattr(self, '_last_write_passed', False))
                        for ck_i, ck in enumerate(chunks4[1:], start=1):
                            nxt4_b = self._write_luhman(ck, seed + 48121 + ck_i * 1009, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                            all4b_ok = all4b_ok and bool(getattr(self, '_last_write_passed', False))
                            prev_ck = ''.join(chunks4[:ck_i])
                            acc4_b = self._stitch_subwords(acc4_b, nxt4_b, gap=_seam_gap(prev_ck, ck, 0.55), left_text=prev_ck, right_text=ck)
                        j4b_ver = verifier.verify_batch([acc4_b], text)[0]
                        if j4b_ver['passed']:
                            self.stats['r3_split_pass'] += 1
                            self._last_write_passed = True
                            return acc4_b
                        if all4b_ok:
                            _record_verified_stitch(acc4_b, j4b_ver)
                        if j4b_ver['edit_sim'] >= best_ver['edit_sim'] + 0.10:
                            best_rows, best_ver = acc4_b, j4b_ver
                elif len(text) == 3 and _depth == 0 and not (fast_mode and best_ver['edit_sim'] >= 0.67):
                    r1 = self._write_luhman(text[0], seed + 33149, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    ok1 = bool(getattr(self, '_last_write_passed', False))
                    r2 = self._write_luhman(text[1], seed + 34157, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    ok2 = bool(getattr(self, '_last_write_passed', False))
                    r3 = self._write_luhman(text[2], seed + 35171, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    ok3 = bool(getattr(self, '_last_write_passed', False))
                    joined3 = self._stitch_subwords(
                        self._stitch_subwords(r1, r2, gap=_seam_gap(text[0], text[1], 0.50), left_text=text[0], right_text=text[1]),
                        r3, gap=_seam_gap(text[1], text[2], 0.50), left_text=text[:2], right_text=text[2],
                    )
                    j3_ver = verifier.verify_batch([joined3], text)[0]
                    if j3_ver['passed']:
                        self.stats['r3_split_pass'] += 1
                        self._last_write_passed = True
                        return joined3
                    if ok1 and ok2 and ok3:
                        _record_verified_stitch(joined3, j3_ver)
                    if j3_ver['edit_sim'] >= best_ver['edit_sim'] + 0.10:
                        best_rows, best_ver = joined3, j3_ver

            # Round 4: 2-char retry sweeping remaining unused style anchors
            if len(text) == 2 and _depth == 0:
                for offset, s_base in ((6, 36187), (7, 40213)):
                    alt_style2 = (base_idx + offset) % max(1, len(self.styles))
                    cands4 = self._sample_batch(
                        text, [seed + s_base, seed + s_base + 1009, seed + s_base + 2017, seed + s_base + 3037],
                        cfg_scale=2.45, steps_mult=1.0, cancel=cancel, progress=progress, style_index=alt_style2,
                    )
                    vers4 = verifier.verify_batch([c[0] for c in cands4], text)
                    passing4 = []
                    for (rows, attn_sc, _), ver in zip(cands4, vers4):
                        rk = _rank(attn_sc, ver)
                        if rk > best_rank:
                            best_rows, best_ver, best_rank = rows, ver, rk
                        if ver['passed']:
                            passing4.append((rk, rows))
                    if passing4:
                        if _depth == 0:
                            self.stats['r4_pass'] += 1
                        self._last_write_passed = True
                        return max(passing4, key=lambda t: t[0])[1]

            # Last-chance verified 2-char chunk stitch before accepting a misspelled raw fallback
            if (_depth == 0 and not best_ver['passed'] and best_verified_stitch is None
                    and 4 <= len(text) <= 8 and ' ' not in text):
                chunks2 = []
                idx_ck = 0
                while idx_ck < len(text):
                    if idx_ck + 1 < len(text) and text[idx_ck].isalpha() and text[idx_ck].lower() == text[idx_ck + 1].lower():
                        chunks2.append(text[idx_ck:idx_ck + 1])
                        idx_ck += 1
                    else:
                        chunks2.append(text[idx_ck:idx_ck + 2])
                        idx_ck += 2
                if len(chunks2) >= 2:
                    acc2 = self._write_luhman(chunks2[0], seed + 49157, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                    all2_ok = bool(getattr(self, '_last_write_passed', False))
                    for ck_i, ck in enumerate(chunks2[1:], start=1):
                        nxt2 = self._write_luhman(ck, seed + 49157 + ck_i * 1009, cancel=cancel, progress=None, style_index=style_index, _depth=_depth + 1)
                        all2_ok = all2_ok and bool(getattr(self, '_last_write_passed', False))
                        prev_ck = ''.join(chunks2[:ck_i])
                        acc2 = self._stitch_subwords(acc2, nxt2, gap=_seam_gap(prev_ck, ck, 0.55), left_text=prev_ck, right_text=ck)
                    j2_ver = verifier.verify_batch([acc2], text)[0]
                    if j2_ver['passed']:
                        self.stats['r3_split_pass'] += 1
                        self._last_write_passed = True
                        return acc2
                    if all2_ok:
                        _record_verified_stitch(acc2, j2_ver)

            if _depth == 0 and not best_ver['passed'] and best_verified_stitch is not None:
                _, vs_rows, vs_ver = best_verified_stitch
                vs_ok = (
                    vs_ver.get('neatness', -5.0) >= -1.4
                    and (
                        vs_ver['pred'].lower() == text.lower()
                        or (vs_ver['edit_sim'] >= 0.80 and len(vs_ver['pred']) == len(text))
                        or best_ver['edit_sim'] < 0.99
                    )
                )
                if vs_ok:
                    self.stats['r3_split_pass'] += 1
                    self._last_write_passed = True
                    return vs_rows

            if _depth == 0 and passing_all:
                self.stats['r2_pass'] += 1
                self._last_write_passed = True
                return max(passing_all, key=lambda t: t[0])[2]

            self._last_write_passed = bool(best_ver['passed'])
            if _depth == 0:
                self.stats['fallback'].append((text, best_ver['pred'], round(best_ver['mean_conf'], 3)))
            return best_rows
        finally:
            if _depth == 0 and not getattr(self, '_resident', False):
                self.release_device()

    def _autocast_ctx(self):
        amp_dtype = getattr(self, '_amp_dtype', None)
        if amp_dtype is not None:
            return self.torch.amp.autocast(self.device, dtype=amp_dtype)
        if getattr(self, '_use_bf16', False):
            return self.torch.amp.autocast(self.device, dtype=self.torch.bfloat16)
        return contextlib.nullcontext()

    def _sample_multi_word_batch(self, items, cfg_scale=None, style_index=None, cancel=None):
        """Run one fused 60-step CFG diffusion pass for up to 16 length-bucketed words (4 on CPU)."""
        import numpy as np
        torch = self.torch
        if not items:
            return {}
        toks_list = [[CHARS.index(c) + 2 for c in w] + [1, 1] for w, _ in items]
        max_t = max(len(t) for t in toks_list)
        lengths = []
        for w, _ in items:
            is_num_m = len(w) >= 2 and any(c.isdigit() for c in w) and all(c in '0123456789.-,' for c in w)
            lengths.append(self._numeric_step_length(w) if is_num_m else self._word_step_length(w))
        max_len = max(lengths)
        B_per = len(items[0][1])
        B_tot = B_per * len(items)
        gens = [torch.Generator(device=self.device).manual_seed(int(s)) for _, seeds in items for s in seeds]
        val = torch.cat([torch.randn((1, max_len, 2), generator=g, device=self.device) for g in gens], dim=0)
        beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=self.device))
        alpha = torch.cumprod(1 - beta, 0)
        idx = 0 if not self.styles else ((style_index if style_index is not None else int(items[0][1][0])) % len(self.styles))
        st_cond = self.styles[idx].to(self.device).expand(B_tot, -1, -1)
        tok_rows = [t + [0] * (max_t - len(t)) for t in toks_list for _ in range(B_per)]
        tok_cond = torch.tensor(tok_rows, dtype=torch.long, device=self.device)
        cfg = self.cfg_scale if cfg_scale is None else float(cfg_scale)
        if cfg > 1.0:
            tok_uncond = torch.tensor([[1, 1] + [0] * (max_t - 2)] * B_tot, dtype=torch.long, device=self.device)
            st_uncond = torch.zeros_like(st_cond)

        with torch.inference_mode(), self._autocast_ctx():
            last_att = None
            for step_i in range(59, -1, -1):
                if cancel and cancel():
                    raise InterruptedError('Generation canceled.')
                sigma = alpha[step_i].sqrt().reshape(1, 1, 1)
                if cfg > 1.0:
                    noise_both, lifts_both, att_both = self.model(
                        torch.cat([val, val], dim=0),
                        torch.cat([tok_cond, tok_uncond], dim=0),
                        sigma.expand(2 * B_tot, 1, 1),
                        torch.cat([st_cond, st_uncond], dim=0),
                    )
                    eps_c, eps_u = noise_both[:B_tot].float(), noise_both[B_tot:].float()
                    noise = eps_u + cfg * (eps_c - eps_u)
                    lifts = lifts_both[:B_tot].float()
                    last_att = att_both[:B_tot].float()
                else:
                    noise, lifts, last_att = self.model(val, tok_cond, sigma.expand(B_tot, 1, 1), st_cond)
                    noise, lifts, last_att = noise.float(), lifts.float(), last_att.float()
                next_alpha = alpha[step_i - 1] if step_i > 1 else 1.0
                val = (val - (1 - alpha[step_i]).sqrt() * noise) / (1 - beta[step_i]).sqrt()
                step_noise = torch.cat([torch.randn((1, max_len, 2), generator=g, device=self.device) for g in gens], dim=0)
                val = val + step_noise * torch.sqrt(torch.as_tensor(1 - next_alpha, device=self.device))
            results = torch.cat([val, lifts], -1).cpu().numpy()
            if not torch.isfinite(val).all():
                raise EngineUnavailable('The personal stroke checkpoint returned invalid strokes. Try regenerating this block.')

        grouped = {}
        for item_i, (text, _) in enumerate(items):
            out = []
            for b_off in range(B_per):
                b = item_i * B_per + b_off
                res = results[b]
                att = last_att[b, :, :, :len(text)].mean(dim=0)
                col_max = att.max(dim=0).values
                min_peak = float(col_max.min())
                col_sum = att.sum(dim=0)
                pos = torch.arange(att.shape[0], device=att.device, dtype=torch.float32)[:, None]
                com = (att * pos).sum(dim=0) / (col_sum + 1e-6)
                mono = float(((com[1:] - com[:-1]) > -0.25).float().mean()) if len(text) > 1 else 1.0
                max_share = float((col_sum / (col_sum.mean() + 1e-6)).max())
                act_ppc = float((np.hypot(res[:, 0], res[:, 1]) > 0.08).sum()) / max(1, len(text))
                score = 2.2 * min_peak + 1.5 * mono - 0.14 * abs(act_ppc - 12.0) - 0.45 * max(0.0, max_share - 2.2)
                passed_fast = (min_peak >= 0.34 and mono >= 0.99 and 9.0 <= act_ppc <= 15.5 and max_share <= 2.2)
                out.append((res, score, passed_fast))
            grouped[item_i] = out
        return grouped

    def write_words_batch(self, word_seed_pairs, cancel=None, style_index=None, progress=None):
        """Synthesize multiple single words together using batched Round 1 + batched Round 2 + single-word fallback."""
        if not word_seed_pairs:
            return []
        if not self.is_luhman or not ocr_verifier.is_available():
            return [self.write(w, s, cancel=cancel, style_index=style_index) for w, s in word_seed_pairs]

        results = [None] * len(word_seed_pairs)
        buckets = {}
        direct_fallbacks = []
        r1_misses = []
        fallback_indices = []
        for idx_p, (w, s) in enumerate(word_seed_pairs):
            if 1 <= len(w) <= 110 and ' ' not in w and all(c in CHARS for c in w):
                is_num_m = len(w) >= 2 and any(c.isdigit() for c in w) and all(c in '0123456789.-,' for c in w)
                slen = self._numeric_step_length(w) if is_num_m else self._word_step_length(w)
                buckets.setdefault(slen // 16, []).append((idx_p, w, s))
            else:
                direct_fallbacks.append(idx_p)

        verifier = ocr_verifier.get_verifier()
        base_idx = 0 if not self.styles else ((style_index if style_index is not None else int(word_seed_pairs[0][1])) % len(self.styles))

        def _rank(attn_score, ver):
            return (
                (12.0 if ver.get('clean_pass') else (8.0 if ver['passed'] else 0.0))
                + (2.0 if ver['exact_case'] else 0.0)
                + 1.8 * ver['mean_conf']
                + 3.0 * ver['min_conf']
                + 1.5 * ver.get('nar_sim', ver['edit_sim'])
                + 3.0 * ver['edit_sim']
                + 1.55 * ver.get('neatness', 0.0)
                + 0.30 * attn_score
            )

        def _pick_accepted(w, cands, vers):
            is_num_w = len(w) >= 2 and any(c.isdigit() for c in w) and all(c in '0123456789.-,' for c in w)
            strict_w = is_num_w or is_all_caps_word(w) or (len(w) == 1 and w.isupper())
            clean = [(_rank(attn_sc, ver), rows) for (rows, attn_sc, _), ver in zip(cands, vers) if ver.get('clean_pass')]
            if not clean and fast_mode and not strict_w:
                cand_pass = [(_rank(attn_sc, ver), ver, rows) for (rows, attn_sc, _), ver in zip(cands, vers) if ver.get('passed')]
                if cand_pass:
                    best_cp = max(cand_pass, key=lambda t: t[0])
                    if best_cp[1].get('neatness', 0.0) >= -1.35:
                        clean = [(best_cp[0], best_cp[2])]
            return max(clean, key=lambda t: t[0])[1] if clean else None

        batch_words = 16 if self.device == 'cuda' else 4
        fast_mode = bool(getattr(self, 'fast_mode', False))
        was_resident = getattr(self, '_resident', False)
        total_words = len(word_seed_pairs)
        done_r1 = 0
        self.pin_to_device()
        try:
            for b_items in buckets.values():
                for start in range(0, len(b_items), batch_words):
                    chunk = b_items[start:start + batch_words]
                    if len(chunk) == 1:
                        direct_fallbacks.append(chunk[0][0])
                        continue
                    batch_in = [(w, [s + j * 1009 for j in range(4)]) for _, w, s in chunk]
                    grouped = self._sample_multi_word_batch(batch_in, cfg_scale=self.cfg_scale, style_index=base_idx, cancel=cancel)
                    for local_i, (orig_i, w, s) in enumerate(chunk):
                        cands = grouped[local_i]
                        vers = verifier.verify_batch([c[0] for c in cands], w)
                        accepted = _pick_accepted(w, cands, vers)
                        if accepted is not None:
                            self.stats['total'] += 1
                            self.stats['r1_pass'] += 1
                            results[orig_i] = accepted
                        else:
                            r1_misses.append((orig_i, w, s))
                    done_r1 += len(chunk)
                    if progress:
                        progress(f'Batch R1: {done_r1}/{total_words} words ({len(r1_misses)} to retry)')

            # Batched Round 2 for Round 1 misses (sharper CFG + shifted style anchor)
            if r1_misses:
                r2_buckets = {}
                for orig_i, w, s in r1_misses:
                    is_num_m = len(w) >= 2 and any(c.isdigit() for c in w) and all(c in '0123456789.-,' for c in w)
                    slen = self._numeric_step_length(w) if is_num_m else self._word_step_length(w)
                    r2_buckets.setdefault(slen // 16, []).append((orig_i, w, s))
                r2_style = (base_idx + 1) % max(1, len(self.styles))
                r2_cfg = min(2.4, self.cfg_scale + 0.35)
                r2_done = 0
                for b_items in r2_buckets.values():
                    for start in range(0, len(b_items), batch_words):
                        chunk = b_items[start:start + batch_words]
                        if len(chunk) == 1:
                            fallback_indices.append(chunk[0][0])
                            continue
                        batch_in = [(w, [s + 6053 + j * 1009 for j in range(4)]) for _, w, s in chunk]
                        grouped = self._sample_multi_word_batch(batch_in, cfg_scale=r2_cfg, style_index=r2_style, cancel=cancel)
                        for local_i, (orig_i, w, _) in enumerate(chunk):
                            cands = grouped[local_i]
                            vers = verifier.verify_batch([c[0] for c in cands], w)
                            accepted = _pick_accepted(w, cands, vers)
                            if accepted is not None:
                                self.stats['total'] += 1
                                self.stats['r2_pass'] += 1
                                results[orig_i] = accepted
                            else:
                                fallback_indices.append(orig_i)
                        r2_done += len(chunk)
                        if progress:
                            progress(f'Batch R2: {r2_done}/{len(r1_misses)} misses ({len(fallback_indices)} remaining)')

            fallback_indices = direct_fallbacks + fallback_indices
            for fb_i, orig_i in enumerate(fallback_indices, start=1):
                w, s = word_seed_pairs[orig_i]
                if progress:
                    progress(f'Fallback {fb_i}/{len(fallback_indices)}: {w}')
                results[orig_i] = self._write_luhman(w, s, cancel=cancel, style_index=style_index)
        finally:
            if not was_resident:
                self.release_device()
        return results

    def write(self, text, seed, cancel=None, progress=None, style_index=None):
        if self.is_luhman:
            return self._write_luhman(text, seed, cancel, progress, style_index=style_index)
        torch = self.torch
        if not 1 <= len(text) <= 110:
            raise ValueError('Each handwriting run must contain between 1 and 110 characters.')
        char_to_id = {c: i for i, c in enumerate(CHARS)}
        tokens = [char_to_id.get(c, len(CHARS) - 1) for c in text]
        length = min(480, max(16, len(text) * 14))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        betas = torch.linspace(1e-4, 0.02, self.t_steps, device=self.device)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self._ensure_on_device()
        try:
            with torch.inference_mode():
                x = torch.randn((1, length, 3), generator=gen, device=self.device)
                tok_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
                for idx in range(self.t_steps - 1, -1, -1):
                    if cancel and cancel():
                        raise InterruptedError('Generation canceled.')
                    t_tensor = torch.full((1,), idx, dtype=torch.long, device=self.device)
                    pred = self.model(x, t_tensor, tok_tensor)
                    a_t = alphas[idx]
                    ab_t = alpha_bars[idx]
                    x = (x - ((1.0 - a_t) / torch.sqrt(1.0 - ab_t)) * pred) / torch.sqrt(a_t)
                    if idx > 0:
                        noise = torch.randn((1, length, 3), generator=gen, device=self.device)
                        x = x + torch.sqrt(betas[idx]) * noise
                    if progress:
                        progress((self.t_steps - idx) / self.t_steps)
                out = x[0].cpu().numpy()
                if not torch.isfinite(x).all():
                    raise EngineUnavailable('The personal stroke checkpoint returned invalid strokes.')
                return out
        finally:
            if not getattr(self, '_resident', False):
                self.release_device()
