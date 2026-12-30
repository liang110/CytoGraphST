"""Tri-scale gated visual-morphology fusion (TS-GMF)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriScaleGatedFusion(nn.Module):
    """Fuses concentric cellular, intermediate and macro visual embeddings with 16D descriptors."""

    def __init__(
        self,
        d_cell: int = 1024,
        d_niche: int = 1024,
        d_macro: int = 1024,
        d_morph: int = 16,
        d_hidden: int = 256,
        dropout: float = 0.15,
        use_scale_cell: bool = True,
        use_scale_niche: bool = True,
        use_scale_macro: bool = True,
        use_morph: bool = True,
    ) -> None:
        super().__init__()
        self.use_scale_cell = use_scale_cell
        self.use_scale_niche = use_scale_niche
        self.use_scale_macro = use_scale_macro
        self.use_morph = use_morph
        self.d_hidden = d_hidden

        cell_in = (d_cell if use_scale_cell else 0) + (d_morph if use_morph else 0)
        if cell_in == 0:
            cell_in = d_cell

        self.proj_cell = nn.Sequential(
            nn.Linear(cell_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_niche = nn.Sequential(
            nn.Linear(d_niche, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_macro = nn.Sequential(
            nn.Linear(d_macro, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(d_hidden * 3, d_hidden),
            nn.Tanh(),
            nn.Linear(d_hidden, 3),
        )
        self.res_proj = nn.Sequential(
            nn.Linear(d_hidden * 3, d_hidden),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_hidden)

    def forward(
        self,
        feat_cell: torch.Tensor,
        feat_niche: torch.Tensor,
        feat_macro: torch.Tensor,
        morph_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cell_parts = []
        if self.use_scale_cell:
            cell_parts.append(feat_cell)
        if self.use_morph:
            cell_parts.append(morph_feats)
        if not cell_parts:
            cell_parts.append(torch.zeros_like(feat_cell))
        h1 = self.proj_cell(torch.cat(cell_parts, dim=-1))

        h2 = self.proj_niche(feat_niche) if self.use_scale_niche else torch.zeros_like(h1)
        h3 = self.proj_macro(feat_macro) if self.use_scale_macro else torch.zeros_like(h1)

        concat_h = torch.cat([h1, h2, h3], dim=-1)
        gate_logits = self.gate_net(concat_h)

        scale_mask = torch.tensor(
            [self.use_scale_cell or self.use_morph, self.use_scale_niche, self.use_scale_macro],
            device=gate_logits.device,
            dtype=torch.bool,
        )
        gate_logits = gate_logits.masked_fill(~scale_mask.unsqueeze(0), -1e4)
        alpha = F.softmax(gate_logits, dim=-1)

        stacked = torch.stack([h1, h2, h3], dim=1)
        weighted = (alpha.unsqueeze(-1) * stacked).sum(dim=1)
        z0 = self.out_norm(weighted + self.res_proj(concat_h))
        return z0, h1, alpha
