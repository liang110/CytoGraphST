"""Dual-space ZINB CytoGraphST model and composite training objective."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from cytographst.models.cytographst import CytoGraphST


def zinb_nll(
    counts: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    zero_logit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-inflated or negative binomial negative log-likelihood on nonnegative integer counts."""
    log_sum = (mu + theta).log()
    log_zero_nb = theta * (theta.log() - log_sum)
    log_nb = (
        log_zero_nb
        + counts * (mu.log() - log_sum)
        + torch.lgamma(counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(counts + 1.0)
    )
    if zero_logit is None:
        return -log_nb.mean()
    log_not_zero = F.logsigmoid(-zero_logit)
    log_prob = torch.where(
        counts == 0,
        torch.logaddexp(F.logsigmoid(zero_logit), log_not_zero + log_zero_nb),
        log_not_zero + log_nb,
    )
    return -log_prob.mean()


def gene_pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean (1 - r_g) across genes with target centred sum of squares above 1e-5."""
    a = pred - pred.mean(dim=0, keepdim=True)
    b = target - target.mean(dim=0, keepdim=True)
    aa = a.square().sum(dim=0)
    bb = b.square().sum(dim=0)
    valid = (bb > 1e-5).float()
    r = (a * b).sum(dim=0) * torch.rsqrt((aa + eps) * (bb + eps))
    return (valid * (1.0 - r.clamp(-1.0, 1.0))).sum() / valid.sum().clamp_min(1.0)


class DualSpaceCytoGraphST(nn.Module):
    """CytoGraphST model linking count working likelihoods, cell log expression and regional totals.

    Trainable downstream parameters at 5,101 genes: 5,267,055 (5.27M).
    """

    def __init__(
        self,
        n_genes: int,
        gene_mean: torch.Tensor,
        gene_max: torch.Tensor | None = None,
        svd_init: torch.Tensor | None = None,
        head: Literal["zinb", "nb"] = "zinb",
        d_cell: int = 1024,
        d_niche: int = 1024,
        d_macro: int = 1024,
        d_morph: int = 16,
        d_hidden: int = 256,
        n_layers: int = 3,
        n_heads: int = 8,
        d_edge_raw: int = 19,
        d_edge: int = 64,
        d_gene: int = 64,
        dropout: float = 0.15,
        zero_rank: int = 48,
        zero_bias_init: float = -2.2,
    ) -> None:
        super().__init__()
        if head not in ("zinb", "nb"):
            raise ValueError(f"Unsupported dual-space head: {head}")
        self.n_genes = n_genes
        self.head = head

        self.backbone = CytoGraphST(
            d_cell=d_cell,
            d_niche=d_niche,
            d_macro=d_macro,
            d_morph=d_morph,
            d_hidden=d_hidden,
            n_genes=n_genes,
            n_layers=n_layers,
            n_heads=n_heads,
            d_edge_raw=d_edge_raw,
            d_edge=d_edge,
            d_gene=d_gene,
            use_cell_graph=True,
            use_distance_decay=True,
            use_gene_graph=True,
            dropout=dropout,
        )
        if svd_init is not None:
            self.backbone.decoder.gene_gcn.init_from_svd(svd_init)

        dec = self.backbone.decoder
        with torch.no_grad():
            for proj in (dec.hybrid_direct_head, dec.hybrid_gcn_proj):
                proj.weight.mul_(0.02)
                proj.bias.zero_()

        self.phi = nn.Parameter(torch.zeros(n_genes))
        mu_vec = gene_mean.detach().float().cpu()
        xmax_vec = torch.ones_like(mu_vec) if gene_max is None else gene_max.detach().float().cpu()
        self.register_buffer("log_gene_mean", (mu_vec + 1e-5).log())
        self.register_buffer("rate_upper", (xmax_vec.clamp_min(1e-8).log() + 2.0).clamp_min(-10.0))

        self.zero_branch: nn.Sequential | None = None
        if head == "zinb":
            self.zero_branch = nn.Sequential(
                nn.Linear(d_hidden, zero_rank),
                nn.Linear(zero_rank, n_genes),
            )
            nn.init.zeros_(self.zero_branch[-1].weight)
            nn.init.constant_(self.zero_branch[-1].bias, zero_bias_init)
            with torch.no_grad():
                dec.hybrid_direct_head.bias.fill_(math.log1p(math.exp(zero_bias_init)))

    def encode(self, batch: Data) -> tuple[torch.Tensor, torch.Tensor]:
        z0, h_cell, scale_gates = self.backbone.fusion(
            feat_cell=batch.feat_cell,
            feat_niche=batch.feat_niche,
            feat_macro=batch.feat_macro,
            morph_feats=batch.morph_feats,
        )
        z = self.backbone.graph_encoder(
            z0=z0,
            h_cell=h_cell,
            edge_index=batch.edge_index,
            edge_attr_geo=batch.edge_attr,
            edge_dist_um=batch.edge_dist_um,
        )
        if hasattr(batch, "core_mask") and batch.core_mask is not None:
            z = z[batch.core_mask]
            scale_gates = scale_gates[batch.core_mask]
        return z.float(), scale_gates

    def decode(self, z: torch.Tensor, gene_adj: torch.Tensor, *, folded: bool = False) -> dict[str, torch.Tensor | None]:
        dec = self.backbone.decoder
        h = dec.prog_proj(z)
        if folded:
            w_eff, b_eff = dec.fold_affine(gene_adj)
            eta = F.linear(h.float(), w_eff, b_eff)
        else:
            direct = dec.hybrid_direct_head(h).float()
            gcn = (dec.hybrid_gcn_proj(h) @ dec.gene_gcn(gene_adj).T).float()
            eta = direct + dec.hybrid_gcn_gate.sigmoid() * gcn
        zero_logit = None if self.zero_branch is None else self.zero_branch(z).float()

        with torch.autocast(z.device.type, enabled=False):
            log_rate = torch.minimum((self.log_gene_mean + eta).clamp_min(-10.0), self.rate_upper)
            mu = log_rate.exp()
            x_hat = mu if zero_logit is None else mu * torch.sigmoid(-zero_logit)
            y_hat = x_hat.log1p()
        return {
            "z": z,
            "eta": eta,
            "mu": mu,
            "x_pred": x_hat,
            "y_pred": y_hat,
            "zero_logit": zero_logit,
        }

    def forward(self, batch: Data, gene_adj: torch.Tensor, *, folded: bool = False) -> dict[str, torch.Tensor | None]:
        z, scale_gates = self.encode(batch)
        out = self.decode(z, gene_adj, folded=folded)
        out["scale_gates"] = scale_gates
        return out

    def compute_losses(
        self,
        out: dict[str, torch.Tensor | None],
        y_true: torch.Tensor,
        raw_counts: torch.Tensor,
        field_indicator: torch.Tensor,
        train_median_library: float,
        epoch: int,
        w_nll: float = 0.75,
        w_wape: float = 0.12,
        nll_sample_size: int = 512,
    ) -> dict[str, torch.Tensor]:
        y_pred = out["y_pred"]
        x_pred = out["x_pred"]
        mu = out["mu"]
        zero_logit = out["zero_logit"]
        assert y_pred is not None and x_pred is not None and mu is not None

        n_cells = y_true.shape[0]
        sample_idx = torch.randperm(n_cells, device=y_true.device)[: min(n_cells, nll_sample_size)]
        counts_s = raw_counts.index_select(0, sample_idx).float()
        lib_s = counts_s.sum(dim=1, keepdim=True)
        valid_lib = lib_s.squeeze(1) > 0
        theta = F.softplus(self.phi) + 1e-3

        if valid_lib.any():
            exposure_s = lib_s[valid_lib] / float(train_median_library)
            mu_s = mu.index_select(0, sample_idx)[valid_lib] * exposure_s
            logit_s = None if zero_logit is None else zero_logit.index_select(0, sample_idx)[valid_lib]
            loss_nll = w_nll * zinb_nll(counts_s[valid_lib], mu_s, theta, logit_s)
        else:
            loss_nll = y_pred.new_zeros(())

        x_true = y_true.expm1()
        field_true = field_indicator @ x_true
        field_pred = field_indicator @ x_pred
        loss_wape = (
            w_wape
            * ((field_pred - field_true).square() + 1e-8).sqrt().sum()
            / field_true.sum().clamp_min(1.0)
        )

        loss_huber = F.huber_loss(y_pred, y_true)
        loss_gene = 0.5 * min(float(epoch) / 5.0, 1.0) * gene_pearson_loss(y_pred, y_true)
        loss_cos = 0.3 * (1.0 - F.cosine_similarity(y_pred, y_true, dim=1, eps=1e-6).mean())
        total = loss_huber + loss_gene + loss_cos + loss_nll + loss_wape

        return {
            "loss": total,
            "huber": loss_huber,
            "gene_corr": loss_gene,
            "cosine": loss_cos,
            "zinb_nll": loss_nll,
            "field_wape": loss_wape,
        }
