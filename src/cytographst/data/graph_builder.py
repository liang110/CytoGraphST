"""Physical 60 um cell-graph construction, 19D geometric edge encoding and gene coexpression graph."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
import torch
from torch_geometric.data import Data


def build_physical_cell_graph(
    coords_um: np.ndarray,
    nuclear_area_um2: np.ndarray | None = None,
    knn_k: int = 12,
    use_delaunay: bool = True,
    max_radius_um: float = 60.0,
    n_rbf: int = 16,
    add_self_loops: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deduplicated bidirectional 12-NN union Delaunay cell graph clipped at 60 um."""
    n_cells = coords_um.shape[0]
    coords = np.asarray(coords_um, dtype=np.float32)
    areas = (
        np.ones(n_cells, dtype=np.float32)
        if nuclear_area_um2 is None
        else np.asarray(nuclear_area_um2, dtype=np.float32).clip(min=1e-4)
    )

    if n_cells == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, n_rbf + 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []

    k_query = min(knn_k + 1, n_cells)
    if k_query > 1:
        tree = cKDTree(coords)
        dists, nbrs = tree.query(coords, k=k_query, distance_upper_bound=max_radius_um, workers=-1)
        if k_query == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]
        rows = np.repeat(np.arange(n_cells, dtype=np.int64), k_query)
        cols = nbrs.reshape(-1).astype(np.int64)
        valid = (cols < n_cells) & (rows != cols) & np.isfinite(dists.reshape(-1))
        src_list.extend([cols[valid], rows[valid]])
        dst_list.extend([rows[valid], cols[valid]])

    if use_delaunay and n_cells >= 4:
        try:
            tri = Delaunay(coords)
            s = tri.simplices
            edges_del = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]])
            d_del = np.linalg.norm(coords[edges_del[:, 0]] - coords[edges_del[:, 1]], axis=1)
            edges_del = edges_del[d_del <= max_radius_um]
            src_list.extend([edges_del[:, 0].astype(np.int64), edges_del[:, 1].astype(np.int64)])
            dst_list.extend([edges_del[:, 1].astype(np.int64), edges_del[:, 0].astype(np.int64)])
        except Exception:
            pass

    if add_self_loops:
        self_idx = np.arange(n_cells, dtype=np.int64)
        src_list.append(self_idx)
        dst_list.append(self_idx)

    src_all = np.concatenate(src_list)
    dst_all = np.concatenate(dst_list)
    keys = src_all * np.int64(n_cells) + dst_all
    _, uniq_idx = np.unique(keys, return_index=True)
    src = src_all[uniq_idx]
    dst = dst_all[uniq_idx]

    delta = coords[src] - coords[dst]
    dist = np.linalg.norm(delta, axis=1).astype(np.float32)
    eps = 1e-6
    unit_dx = (delta[:, 0] / (dist + eps)).astype(np.float32)
    unit_dy = (delta[:, 1] / (dist + eps)).astype(np.float32)
    is_self = src == dst
    unit_dx[is_self] = 0.0
    unit_dy[is_self] = 0.0

    centers = np.linspace(0.0, max_radius_um, n_rbf, dtype=np.float32)
    sigma = (max_radius_um / max(n_rbf - 1, 1)) * 1.25
    rbf = np.exp(-0.5 * ((dist[:, None] - centers[None, :]) / sigma) ** 2).astype(np.float32)
    log_area_ratio = np.log((areas[src] + eps) / (areas[dst] + eps)).astype(np.float32)[:, None]

    edge_attr_geo = np.concatenate([rbf, unit_dx[:, None], unit_dy[:, None], log_area_ratio], axis=1).astype(np.float32)
    edge_index = np.vstack([src, dst]).astype(np.int64)
    return edge_index, edge_attr_geo, dist


def build_gene_coexpression_graph(
    train_expr: np.ndarray,
    topk: int = 15,
    min_corr: float = 0.20,
    d_gene: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct training-core normalized gene coexpression adjacency and 64D SVD embeddings."""
    _, n_genes = train_expr.shape
    x = np.asarray(train_expr, dtype=np.float32)
    x_c = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x_c, axis=0, keepdims=True).clip(min=1e-6)
    x_n = x_c / norms
    corr = (x_n.T @ x_n).astype(np.float32)
    np.fill_diagonal(corr, -1.0)

    rows, cols, vals = [], [], []
    k_eff = min(topk, max(n_genes - 1, 1))
    nonconst = (norms.ravel() > 1e-6)
    for g in range(n_genes):
        if not nonconst[g]:
            continue
        row = corr[g]
        top_idx = np.argpartition(row, -k_eff)[-k_eff:]
        keep = top_idx[(row[top_idx] >= min_corr) & nonconst[top_idx]]
        if len(keep) > 0:
            rows.append(np.full(len(keep), g, dtype=np.int64))
            cols.append(keep.astype(np.int64))
            vals.append(row[keep].astype(np.float32))

    self_g = np.arange(n_genes, dtype=np.int64)
    rows.append(self_g)
    cols.append(self_g)
    vals.append(np.ones(n_genes, dtype=np.float32))

    adj = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_genes, n_genes),
        dtype=np.float32,
    ).tocsr()
    adj = adj.maximum(adj.T)

    deg = np.asarray(adj.sum(axis=1)).ravel().clip(min=1e-12)
    d_inv_sqrt = sp.diags(np.power(deg, -0.5).astype(np.float32))
    adj_norm = (d_inv_sqrt @ adj @ d_inv_sqrt).tocoo()
    gene_adj = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([adj_norm.row, adj_norm.col]).astype(np.int64)),
        torch.from_numpy(adj_norm.data.astype(np.float32)),
        size=(n_genes, n_genes),
    ).coalesce()

    torch.manual_seed(seed)
    zt = torch.from_numpy(x_n)
    q = min(d_gene, zt.shape[0], zt.shape[1])
    svd = torch.zeros((n_genes, d_gene), dtype=torch.float32)
    if q >= 2:
        u, _, _ = torch.svd_lowrank(zt.T, q=q, niter=4)
        svd[:, :q] = torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
    return gene_adj, svd


def make_pyg_subgraph(
    feat_cell: np.ndarray,
    feat_niche: np.ndarray,
    feat_macro: np.ndarray,
    morph_feats: np.ndarray,
    coords_um: np.ndarray,
    core_mask: np.ndarray,
    slide_int_id: int = 0,
    nuclear_area_um2: np.ndarray | None = None,
    knn_k: int = 12,
    use_delaunay: bool = True,
    max_radius_um: float = 60.0,
    n_rbf: int = 16,
) -> Data:
    """Create a PyTorch Geometric Data object for one 320 um core + 60 um context window."""
    n_nodes = coords_um.shape[0]
    area_proxy = (
        np.asarray(nuclear_area_um2, dtype=np.float32).clip(min=1e-4)
        if nuclear_area_um2 is not None
        else np.ones(n_nodes, dtype=np.float32)
    )
    edge_index, edge_attr_geo, edge_dist = build_physical_cell_graph(
        coords_um=coords_um,
        nuclear_area_um2=area_proxy,
        knn_k=knn_k,
        use_delaunay=use_delaunay,
        max_radius_um=max_radius_um,
        n_rbf=n_rbf,
        add_self_loops=True,
    )
    return Data(
        num_nodes=n_nodes,
        feat_cell=torch.from_numpy(np.asarray(feat_cell, dtype=np.float32)),
        feat_niche=torch.from_numpy(np.asarray(feat_niche, dtype=np.float32)),
        feat_macro=torch.from_numpy(np.asarray(feat_macro, dtype=np.float32)),
        morph_feats=torch.from_numpy(np.asarray(morph_feats, dtype=np.float32)),
        pos=torch.from_numpy(np.asarray(coords_um, dtype=np.float32)),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr_geo),
        edge_dist_um=torch.from_numpy(edge_dist),
        core_mask=torch.from_numpy(np.asarray(core_mask, dtype=bool)),
        slide_idx=torch.full((n_nodes,), int(slide_int_id), dtype=torch.long),
    )
