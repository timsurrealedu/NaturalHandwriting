"""Optional loader for Colab Pro fine-tuned personal stroke diffusion checkpoints."""
import math
from pathlib import Path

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

    def __init__(self, checkpoint_path):
        import torch
        from torch import nn

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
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

    def _write_luhman(self, text, seed, cancel=None, progress=None, style_index=None):
        torch = self.torch
        if any(char not in CHARS for char in text):
            raise InvalidText('This text contains symbols outside the handwriting checkpoint. Put mathematical notation in an equation block.')
        if not 1 <= len(text) <= 110:
            raise InvalidText('Each handwriting run must contain between 1 and 110 characters.')
        tokens = [CHARS.index(char) + 2 for char in text] + [1, 1]
        length = max(32, int(round(len(text) * self.steps_per_char)))
        length = ((length + 7) // 8) * 8
        gen = torch.Generator(device=self.device).manual_seed(seed)
        rand = lambda: torch.randn((1, length, 2), generator=gen, device=self.device)
        beta = 0.02 + torch.exp(torch.linspace(math.log(1e-5), math.log(0.4), 60, device=self.device))
        alpha = torch.cumprod(1 - beta, 0)
        idx = 0 if not self.styles else (style_index % len(self.styles) if style_index is not None else seed % len(self.styles))
        st_cond = self.styles[idx].to(self.device)
        tok_cond = torch.tensor([tokens], dtype=torch.long, device=self.device)
        cfg = self.cfg_scale
        if cfg > 1.0:
            tok_uncond = torch.tensor([[1, 1] + [0] * (len(tokens) - 2)], dtype=torch.long, device=self.device)
            st_uncond = torch.zeros_like(st_cond)

        self.model.to(self.device)
        try:
            with torch.inference_mode():
                value = rand()
                for step_i in range(59, -1, -1):
                    if cancel and cancel():
                        raise InterruptedError('Generation canceled.')
                    sigma = alpha[step_i].sqrt().reshape(1, 1, 1)
                    if cfg > 1.0:
                        noise_both, lifts_both, _ = self.model(
                            torch.cat([value, value], dim=0),
                            torch.cat([tok_cond, tok_uncond], dim=0),
                            sigma.expand(2, 1, 1),
                            torch.cat([st_cond, st_uncond], dim=0),
                        )
                        eps_c, eps_u = noise_both[:1], noise_both[1:]
                        noise = eps_u + cfg * (eps_c - eps_u)
                        lifts = lifts_both[:1]
                    else:
                        noise, lifts, _ = self.model(value, tok_cond, sigma, st_cond)
                    next_alpha = alpha[step_i - 1] if step_i > 1 else 1.0
                    value = (value - (1 - alpha[step_i]).sqrt() * noise) / (1 - beta[step_i]).sqrt()
                    value = value + rand() * torch.sqrt(torch.as_tensor(1 - next_alpha, device=self.device))
                    if progress:
                        progress((60 - step_i) / 60)
                result = torch.cat([value, lifts], -1)[0].cpu().numpy()
                if not torch.isfinite(value).all():
                    raise EngineUnavailable('The personal stroke checkpoint returned invalid strokes. Try regenerating this block.')
                return result
        finally:
            self.model.to('cpu')
            if self.device == 'cuda':
                torch.cuda.empty_cache()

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
        self.model.to(self.device)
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
            self.model.to('cpu')
            if self.device == 'cuda':
                torch.cuda.empty_cache()
