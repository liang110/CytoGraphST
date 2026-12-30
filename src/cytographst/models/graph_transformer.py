"""Distance-aware cell-graph transformer (DA-CGT)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2)
        self.w3 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2))


class DistanceAwareGraphTransformerLayer(MessagePassing):
    """Edge-conditioned multi-head graph attention layer with learnable log-distance penalties."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge: int = 64,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_distance_decay: bool = True,
    ) -> None:
        super().__init__(aggr="add", node_dim=0)
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.use_distance_decay = use_distance_decay

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.ek_proj = nn.Linear(d_edge, d_model, bias=False)
        self.ev_proj = nn.Linear(d_edge, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.gamma_raw = nn.Parameter(torch.linspace(-1.0, 0.5, n_heads))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 2, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_dist_um: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        n_nodes = h.size(0)
        q = self.q_norm(self.q_proj(h).view(n_nodes, self.n_heads, self.d_head))
        k = self.k_norm(self.k_proj(h).view(n_nodes, self.n_heads, self.d_head))
        v = self.v_proj(h).view(n_nodes, self.n_heads, self.d_head)

        ek = self.ek_proj(edge_emb).view(-1, self.n_heads, self.d_head)
        ev = self.ev_proj(edge_emb).view(-1, self.n_heads, self.d_head)

        out = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            ek=ek,
            ev=ev,
            edge_dist_um=edge_dist_um,
            size=(n_nodes, n_nodes),
        )
        out = out.reshape(n_nodes, self.d_model)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x

    def message(
        self,
        q_i: torch.Tensor,
        k_j: torch.Tensor,
        v_j: torch.Tensor,
        ek: torch.Tensor,
        ev: torch.Tensor,
        edge_dist_um: torch.Tensor,
        index: torch.Tensor,
        ptr: torch.Tensor | None,
        size_i: int | None,
    ) -> torch.Tensor:
        logits = ((q_i * (k_j + ek)).sum(dim=-1) * self.scale).float()
        if self.use_distance_decay:
            gamma = F.softplus(self.gamma_raw).float().unsqueeze(0)
            dist_pen = gamma * torch.log1p(edge_dist_um.float().clamp(min=0.0)).unsqueeze(-1)
            logits = logits - dist_pen

        alpha = softmax(logits, index, ptr, size_i)
        alpha = self.attn_drop(alpha).to(v_j.dtype)
        return alpha.unsqueeze(-1) * (v_j + ev)


class DistanceAwareCellGraphTransformer(nn.Module):
    """Multi-layer cell-graph encoder over 60 um directed graphs with 20D edge attributes."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge_raw: int = 19,
        d_edge: int = 64,
        n_layers: int = 3,
        n_heads: int = 8,
        dropout: float = 0.15,
        use_cell_graph: bool = True,
        use_distance_decay: bool = True,
    ) -> None:
        super().__init__()
        self.use_cell_graph = use_cell_graph
        if use_cell_graph:
            self.edge_encoder = nn.Sequential(
                nn.Linear(d_edge_raw + 1, d_edge),
                nn.LayerNorm(d_edge),
                nn.GELU(),
                nn.Linear(d_edge, d_edge),
                nn.LayerNorm(d_edge),
            )
            self.layers = nn.ModuleList(
                [
                    DistanceAwareGraphTransformerLayer(
                        d_model=d_model,
                        d_edge=d_edge,
                        n_heads=n_heads,
                        dropout=dropout,
                        use_distance_decay=use_distance_decay,
                    )
                    for _ in range(n_layers)
                ]
            )
        else:
            d_mid = int(round((3 * d_model) / 2))
            self.cell_only_layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "norm1": nn.LayerNorm(d_model),
                            "mlp": nn.Sequential(
                                nn.Linear(d_model, d_mid),
                                nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(d_mid, d_model),
                                nn.Dropout(dropout),
                            ),
                            "norm2": nn.LayerNorm(d_model),
                            "ffn": SwiGLU(d_model, d_model * 2, dropout=dropout),
                            "drop": nn.Dropout(dropout),
                        }
                    )
                    for _ in range(n_layers)
                ]
            )

    def forward(
        self,
        z0: torch.Tensor,
        h_cell: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr_geo: torch.Tensor,
        edge_dist_um: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_cell_graph:
            z = z0
            for blk in self.cell_only_layers:
                z = z + blk["mlp"](blk["norm1"](z))
                z = z + blk["drop"](blk["ffn"](blk["norm2"](z)))
            return z

        if edge_index.numel() == 0:
            return z0

        src, dst = edge_index[0], edge_index[1]
        h_norm = F.normalize(h_cell, p=2, dim=-1, eps=1e-6)
        cos_sim = (h_norm[dst] * h_norm[src]).sum(dim=-1, keepdim=True)
        edge_emb = self.edge_encoder(torch.cat([edge_attr_geo, cos_sim], dim=-1))

        z = z0
        for layer in self.layers:
            z = layer(z, edge_index, edge_emb, edge_dist_um)
        return z
