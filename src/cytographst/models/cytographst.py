"""CytoGraphST multiscale cell-graph backbone assembling TS-GMF, DA-CGT and Hybrid Gene-GCN."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Data

from cytographst.models.fusion import TriScaleGatedFusion
from cytographst.models.gene_decoder import HybridGeneCoExprDecoder
from cytographst.models.graph_transformer import DistanceAwareCellGraphTransformer


class CytoGraphST(nn.Module):
    """Multiscale cell-graph transformer and hybrid gene-coexpression backbone."""

    def __init__(
        self,
        d_cell: int = 1024,
        d_niche: int = 1024,
        d_macro: int = 1024,
        d_morph: int = 16,
        d_hidden: int = 256,
        n_genes: int = 5101,
        n_layers: int = 3,
        n_heads: int = 8,
        d_edge_raw: int = 19,
        d_edge: int = 64,
        d_gene: int = 64,
        use_scale_cell: bool = True,
        use_scale_niche: bool = True,
        use_scale_macro: bool = True,
        use_morph: bool = True,
        use_cell_graph: bool = True,
        use_distance_decay: bool = True,
        use_gene_graph: bool = True,
        softplus_beta: float = 5.0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.fusion = TriScaleGatedFusion(
            d_cell=d_cell,
            d_niche=d_niche,
            d_macro=d_macro,
            d_morph=d_morph,
            d_hidden=d_hidden,
            dropout=dropout,
            use_scale_cell=use_scale_cell,
            use_scale_niche=use_scale_niche,
            use_scale_macro=use_scale_macro,
            use_morph=use_morph,
        )
        self.graph_encoder = DistanceAwareCellGraphTransformer(
            d_model=d_hidden,
            d_edge_raw=d_edge_raw,
            d_edge=d_edge,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            use_cell_graph=use_cell_graph,
            use_distance_decay=use_distance_decay,
        )
        self.decoder = HybridGeneCoExprDecoder(
            d_hidden=d_hidden,
            n_genes=n_genes,
            d_gene=d_gene,
            use_gene_graph=use_gene_graph,
            softplus_beta=softplus_beta,
            dropout=dropout,
        )

    def forward(
        self,
        batch: Data,
        gene_adj: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z0, h_cell, scale_gates = self.fusion(
            feat_cell=batch.feat_cell,
            feat_niche=batch.feat_niche,
            feat_macro=batch.feat_macro,
            morph_feats=batch.morph_feats,
        )
        z_latent = self.graph_encoder(
            z0=z0,
            h_cell=h_cell,
            edge_index=batch.edge_index,
            edge_attr_geo=batch.edge_attr,
            edge_dist_um=batch.edge_dist_um,
        )
        dec_out = self.decoder(z=z_latent, gene_adj=gene_adj)
        dec_out["z_latent"] = z_latent
        dec_out["scale_gates"] = scale_gates
        return dec_out
