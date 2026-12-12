"""Optional loader for Colab Pro fine-tuned personal stroke diffusion checkpoints."""
from pathlib import Path

from .neural import CHARS, EngineUnavailable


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
    """Runs a user's Colab-trained StrokeDenoiser checkpoint (from colab/01_finetune_stroke_diffusion.ipynb)."""

    def __init__(self, checkpoint_path):
        import torch
        from torch import nn

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        self.model = model.eval()
        self.t_steps = t_steps

    def write(self, text, seed, cancel=None, progress=None):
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
