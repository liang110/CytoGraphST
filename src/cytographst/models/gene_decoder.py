"""Hybrid gene-coexpression graph decoder (Hybrid Gene-GCN)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneCoExprGCN(nn.Module):
    """Two-layer normalized graph convolution over a training-fold gene coexpression graph."""

    def __init__(self, n_genes: int, d_gene: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.d_gene = d_gene
        self.gene_embed = nn.Parameter(torch.empty(n_genes, d_gene))
        nn.init.xavier_uniform_(self.gene_embed)

        self.w1 = nn.Linear(d_gene, d_gene, bias=False)
        self.w2 = nn.Linear(d_gene, d_gene, bias=False)
        self.norm = nn.LayerNorm(d_gene)
        self.drop = nn.Dropout(dropout)

    def init_from_svd(self, init_matrix: torch.Tensor) -> None:
        """Initialize gene embeddings from truncated SVD loadings on training cores."""
        with torch.no_grad():
            assert init_matrix.shape == (self.n_genes, self.d_gene)
            self.gene_embed.copy_(init_matrix)

    def forward(self, gene_adj: torch.Tensor | None = None) -> torch.Tensor:
        e0 = self.gene_embed
        if gene_adj is None:
            return self.norm(e0)
        orig_dtype = e0.dtype
        with torch.amp.autocast(device_type=e0.device.type, enabled=False):
            e_f = e0.float()
            adj_f = gene_adj.float()
            h = torch.sparse.mm(adj_f, e_f) if adj_f.is_sparse else torch.matmul(adj_f, e_f)
            h = self.drop(F.gelu(self.w1(h.to(self.w1.weight.dtype)).float()))
            h = torch.sparse.mm(adj_f, h) if adj_f.is_sparse else torch.matmul(adj_f, h)
            h = self.w2(h.to(self.w2.weight.dtype)).float()
            out = self.norm((e_f + h).to(self.norm.weight.dtype))
        return out.to(orig_dtype)


class HybridGeneCoExprDecoder(nn.Module):
    """Combines direct linear readout D0(h) with gated gene-program projection through E."""

    def __init__(
        self,
        d_hidden: int = 256,
        n_genes: int = 5101,
        d_gene: int = 64,
        use_gene_graph: bool = True,
        softplus_beta: float = 5.0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.n_genes = n_genes
        self.d_gene = d_gene
        self.use_gene_graph = use_gene_graph
        self.softplus_beta = softplus_beta

        self.prog_proj = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if use_gene_graph:
            self.hybrid_direct_head = nn.Linear(d_hidden, n_genes)
            self.hybrid_gcn_proj = nn.Linear(d_hidden, d_gene)
            self.gene_gcn = GeneCoExprGCN(n_genes=n_genes, d_gene=d_gene, dropout=dropout)
            self.hybrid_gcn_gate = nn.Parameter(torch.full((n_genes,), -0.5))
        else:
            self.direct_head = nn.Linear(d_hidden, n_genes)

    def rate_logits(self, z: torch.Tensor, gene_adj: torch.Tensor | None = None) -> torch.Tensor:
        h = self.prog_proj(z)
        if not self.use_gene_graph:
            return self.direct_head(h)
        direct = self.hybrid_direct_head(h)
        u = self.hybrid_gcn_proj(h)
        e_gene = self.gene_gcn(gene_adj)
        gate = torch.sigmoid(self.hybrid_gcn_gate).to(h.dtype).unsqueeze(0)
        return direct + gate * torch.matmul(u, e_gene.t())

    @torch.no_grad()
    def fold_affine(self, gene_adj: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse the two rate branches in Eq. (3) into one affine map (W_eff, b_eff) of h_i."""
        if not self.use_gene_graph:
            return self.direct_head.weight.detach().float(), self.direct_head.bias.detach().float()
        e_gene = self.gene_gcn(gene_adj).float()
        gate = torch.sigmoid(self.hybrid_gcn_gate.float())
        scaled_e = gate.unsqueeze(1) * e_gene
        w_eff = self.hybrid_direct_head.weight.float() + scaled_e @ self.hybrid_gcn_proj.weight.float()
        b_eff = self.hybrid_direct_head.bias.float() + scaled_e @ self.hybrid_gcn_proj.bias.float()
        return w_eff, b_eff

    def forward(self, z: torch.Tensor, gene_adj: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        eta = self.rate_logits(z, gene_adj)
        return {"eta": eta, "y_pred": F.softplus(eta, beta=self.softplus_beta)}
