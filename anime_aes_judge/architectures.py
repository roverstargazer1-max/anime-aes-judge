"""Neural fusion architectures and calibration used by the released judge heads."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


TIER5_CUTS = (4.0, 6.0, 7.0, 8.0)


def l2_norm_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


_CUT_W_CACHE: dict[tuple[float, ...], torch.Tensor] = {}


def _get_cut_w(vals, device) -> torch.Tensor:
    key = tuple(float(v) for v in vals)
    t = _CUT_W_CACHE.get(key)
    if t is None or t.device != device:
        t = torch.tensor(key, device=device, dtype=torch.float32)
        _CUT_W_CACHE[key] = t
    return t


class FiLMResOrdinalMLP(nn.Module):
    """Low-variance proportional concat Residual MLP modulated by a compact FiLM gate on the last (meta_tab) block.

    Avoids over-expanding small scalar prior blocks to 256-d while still letting comic/monochrome/resolution
    context dynamically reweight each backbone block before and after projection.
    """

    def __init__(self, dims: list[int], hidden: int = 640, dropout: float = 0.45, mod_drop: float = 0.14):
        super().__init__()
        self.dims = dims
        self.n_vis = len(dims) - 1
        self.mod_drop = mod_drop
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        # Scale each block by 1/sqrt(d/256) naturally so no block dominates solely by dimensionality
        init_s = [math.log(math.exp(1.0 / math.sqrt(max(1.0, d / 384.0))) - 1.0) for d in dims]
        self.scales = nn.Parameter(torch.tensor(init_s, dtype=torch.float32))
        meta_d = dims[-1]
        self.vis_gate = nn.Sequential(
            nn.Linear(meta_d, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, self.n_vis),
        )
        nn.init.zeros_(self.vis_gate[-1].weight)
        nn.init.zeros_(self.vis_gate[-1].bias)
        total_d = sum(dims)
        self.stem = nn.Sequential(
            nn.Dropout(dropout * 0.65),
            nn.Linear(total_d, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.film = nn.Sequential(nn.Linear(meta_d, 64), nn.SiLU(), nn.Linear(64, hidden * 2))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.mid = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.55),
        )
        h2 = hidden // 2
        self.shared_z = nn.Linear(h2, 1)
        self.head4 = nn.Linear(h2, 4)
        self.head_r = nn.Linear(h2, 1)
        self.alpha_res = nn.Parameter(torch.tensor(0.4))

    def forward(self, blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        meta = self.norms[-1](blocks[-1]) * F.softplus(self.scales[-1])
        vg = 1.0 + 0.55 * torch.tanh(self.vis_gate(meta))  # [B, n_vis], centered at 1.0
        xs = []
        for i in range(self.n_vis):
            xi = self.norms[i](blocks[i]) * F.softplus(self.scales[i]) * vg[:, i : i + 1]
            xs.append(xi)
        if self.training and self.mod_drop > 0 and self.n_vis >= 4:
            keep = (torch.rand(meta.size(0), self.n_vis, device=meta.device) >= self.mod_drop).float()
            too_few = keep.sum(dim=1, keepdim=True) < 3.0
            keep = torch.where(too_few, torch.ones_like(keep), keep)
            scale = self.n_vis / keep.sum(dim=1, keepdim=True)
            xs = [xs[i] * (keep[:, i : i + 1] * scale) for i in range(self.n_vis)]
        xs.append(meta)
        h = self.stem(torch.cat(xs, dim=1))
        gamma, beta = self.film(meta).chunk(2, dim=1)
        h = h * (1.0 + 0.35 * torch.tanh(gamma)) + 0.35 * beta
        h = F.silu(h + self.mid(h))
        h = self.out_proj(h)
        zb = self.shared_z(h)
        logits4 = zb + self.alpha_res * self.head4(h)
        w_c = _get_cut_w((0.16, 0.24, 0.42, 0.18), logits4.device)
        z = 0.55 * zb.squeeze(-1) + 0.25 * self.head_r(h).squeeze(-1) + 0.20 * (logits4 * w_c).sum(dim=1)
        return logits4, z


class GatedMultiBranchJudge(nn.Module):
    """Per-backbone projection + image-dependent softmax/sigmoid gating + residual FFN + modality dropout."""

    def __init__(self, dims: list[int], proj_dim: int = 256, hidden: int = 512, dropout: float = 0.40, mod_drop: float = 0.15, n_res: int = 1):
        super().__init__()
        self.mod_drop = mod_drop
        self.n_mod = len(dims)
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d),
                nn.Dropout(min(0.45, dropout * 0.65) if d >= 128 else dropout * 0.2),
                nn.Linear(d, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.SiLU(),
            )
            for d in dims
        ])
        cat_d = proj_dim * self.n_mod
        # Sample-adaptive gating across modalities
        self.gate = nn.Sequential(
            nn.Linear(cat_d, self.n_mod * 16),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(self.n_mod * 16, self.n_mod),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(cat_d + proj_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(n_res)
        ])
        self.head4 = nn.Linear(hidden, 4)
        self.head_r = nn.Linear(hidden, 1)
        # Residual monotone bias head from shared scalar quality
        self.shared_z = nn.Linear(hidden, 1)
        self.alpha_res = nn.Parameter(torch.tensor(0.35))

    def forward(self, blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        hs = [proj(b) for proj, b in zip(self.projs, blocks)]  # list of [B, P]
        stack = torch.stack(hs, dim=1)  # [B, M, P]
        if self.training and self.mod_drop > 0 and self.n_mod >= 3:
            keep = (torch.rand(stack.size(0), self.n_mod, 1, device=stack.device) >= self.mod_drop).float()
            # Ensure at least 2 modalities stay active per sample
            too_few = keep.sum(dim=1, keepdim=True) < 2.0
            keep = torch.where(too_few, torch.ones_like(keep), keep)
            stack = stack * keep * (self.n_mod / keep.sum(dim=1, keepdim=True))
        flat = stack.reshape(stack.size(0), -1)
        g = torch.sigmoid(self.gate(flat)) * 2.0  # mean ~1.0 at init
        gated = stack * g.unsqueeze(-1)
        pooled = gated.mean(dim=1)
        h = self.in_proj(torch.cat([gated.reshape(stack.size(0), -1), pooled], dim=1))
        for rb in self.res_blocks:
            h = F.silu(h + rb(h))
        z_base = self.shared_z(h)
        logits4 = z_base + self.alpha_res * self.head4(h)
        w_c = _get_cut_w((0.16, 0.24, 0.42, 0.18), logits4.device)
        z = 0.55 * z_base.squeeze(-1) + 0.25 * self.head_r(h).squeeze(-1) + 0.20 * (logits4 * w_c).sum(dim=1)
        return logits4, z


class CrossModalityTransformerJudge(nn.Module):
    """Treat each visual backbone / mid-layer / detail-crop / stats vector as a token and fuse via pre-LN Transformer."""

    def __init__(self, dims: list[int], d_model: int = 256, nhead: int = 4, num_layers: int = 2, dropout: float = 0.35, mod_drop: float = 0.15):
        super().__init__()
        self.n_mod = len(dims)
        self.mod_drop = mod_drop
        self.tokenizers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d),
                nn.Dropout(min(0.45, dropout * 0.6) if d >= 128 else dropout * 0.2),
                nn.Linear(d, d_model),
                nn.LayerNorm(d_model),
            )
            for d in dims
        ])
        self.mod_embed = nn.Parameter(torch.randn(1, self.n_mod + 1, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model * 2)
        self.drop = nn.Dropout(dropout)
        self.shared_z = nn.Linear(d_model * 2, 1)
        self.head4 = nn.Linear(d_model * 2, 4)

    def forward(self, blocks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        B = blocks[0].size(0)
        toks = torch.stack([tok(b) for tok, b in zip(self.tokenizers, blocks)], dim=1)  # [B, M, D]
        if self.training and self.mod_drop > 0 and self.n_mod >= 3:
            keep = (torch.rand(B, self.n_mod, 1, device=toks.device) >= self.mod_drop).float()
            too_few = keep.sum(dim=1, keepdim=True) < 2.0
            keep = torch.where(too_few, torch.ones_like(keep), keep)
            toks = toks * keep
        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, toks], dim=1) + self.mod_embed
        out = self.encoder(seq)
        h = self.drop(self.norm(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=1)))
        zb = self.shared_z(h)
        logits4 = zb + 0.4 * self.head4(h)
        w_c = _get_cut_w((0.16, 0.24, 0.42, 0.18), logits4.device)
        z = 0.65 * zb.squeeze(-1) + 0.35 * (logits4 * w_c).sum(dim=1)
        return logits4, z


def raw_to_score_10(probs4: np.ndarray, z_rank: np.ndarray, cal: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Combine cumulative probabilities + rank logit into a single smooth signal and map cleanly onto [1.0, 10.0]."""
    p = np.clip(probs4.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    # Weighted monotone combination emphasizing the 7-point cumulative cut
    z_sig = 0.18 * logit_p[:, 0] + 0.24 * logit_p[:, 1] + 0.38 * logit_p[:, 2] + 0.20 * logit_p[:, 3]
    if z_rank is not None:
        zr = z_rank.astype(np.float64)
        z_sig = 0.78 * z_sig + 0.22 * zr
    if cal is None:
        # Uncalibrated intuitive expectation onto [1, 10]
        sc = 1.0 + 3.0 * p[:, 0] + 2.0 * p[:, 1] + 1.0 * p[:, 2] + 1.0 * p[:, 3] + 1.8 * (p[:, 3] ** 2)
        return np.clip(sc, 1.0, 10.0), z_sig

    t4, t6, t7, t8 = cal["cuts_z"]
    s_lo, s_hi = cal["scale_lo"], cal["scale_hi"]
    out = np.empty_like(z_sig)
    m0 = z_sig < t4
    m1 = (z_sig >= t4) & (z_sig < t6)
    m2 = (z_sig >= t6) & (z_sig < t7)
    m3 = (z_sig >= t7) & (z_sig < t8)
    m4 = z_sig >= t8
    # Smooth tail compression into [1.0, 4.0) and [8.0, 10.0]
    out[m0] = 1.0 + 3.0 * (2.0 / (1.0 + np.exp((t4 - z_sig[m0]) / max(s_lo, 0.15))))
    out[m1] = 4.0 + 2.0 * (z_sig[m1] - t4) / max(t6 - t4, 1e-4)
    out[m2] = 6.0 + 1.0 * (z_sig[m2] - t6) / max(t7 - t6, 1e-4)
    out[m3] = 7.0 + 1.0 * (z_sig[m3] - t7) / max(t8 - t7, 1e-4)
    out[m4] = 8.0 + 2.0 * (2.0 / (1.0 + np.exp(-(z_sig[m4] - t8) / max(s_hi, 0.15))) - 1.0)
    return np.clip(out, 1.0, 10.0), z_sig
