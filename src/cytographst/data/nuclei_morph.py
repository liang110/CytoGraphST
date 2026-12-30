"""16D nuclear geometry, H&E optical density and local spatial density descriptors."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

_HE_STAIN_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)
_HE_INV = np.linalg.inv(_HE_STAIN_MATRIX.T).astype(np.float32)


def rgb_to_he_od(rgb_uint8: np.ndarray, io: float = 240.0) -> tuple[np.ndarray, np.ndarray]:
    """Ruifrok-Johnston colour deconvolution returning haematoxylin and eosin optical densities."""
    rgb = np.asarray(rgb_uint8, dtype=np.float32).clip(min=1.0, max=255.0)
    od = (-np.log(rgb / io)).clip(min=0.0)
    stains = od @ _HE_INV.T
    return stains[..., 0].clip(min=0.0), stains[..., 1].clip(min=0.0)


def compute_polygon_geometry_batch(polygons_um: list[np.ndarray | None]) -> np.ndarray:
    """Compute nuclear area and seven shape descriptors from polygon coordinates in micrometres."""
    n = len(polygons_um)
    geom = np.zeros((n, 8), dtype=np.float32)
    eps = 1e-6

    for i, poly in enumerate(polygons_um):
        if poly is None or len(poly) < 3:
            geom[i] = [25.0, 18.0, 0.8, 0.5, 0.9, 1.2, 5.6, 0.75]
            continue
        pts = np.asarray(poly, dtype=np.float64)
        x, y = pts[:, 0], pts[:, 1]
        x_next = np.roll(x, -1)
        y_next = np.roll(y, -1)
        area = max(0.5 * abs(np.sum(x * y_next - x_next * y)), 1.0)
        perim = max(float(np.sum(np.hypot(x_next - x, y_next - y))), 1.0)

        circularity = min(1.0, (4.0 * np.pi * area) / (perim * perim + eps))
        equiv_diam = np.sqrt(4.0 * area / np.pi)

        centered = pts - pts.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(len(pts), 1)
        eigvals = np.linalg.eigvalsh(cov).clip(min=eps)
        lam_min, lam_max = float(eigvals[0]), float(eigvals[1])
        ecc = np.sqrt(max(0.0, 1.0 - lam_min / (lam_max + eps)))
        aspect = min(float(np.sqrt(lam_max / (lam_min + eps))), 10.0)

        w = max(float(x.max() - x.min()), eps)
        h = max(float(y.max() - y.min()), eps)
        extent = min(1.0, area / (w * h + eps))
        solidity = min(1.0, max(0.3, circularity**0.25 * 0.5 + extent * 0.5))

        geom[i] = [area, perim, circularity, ecc, solidity, aspect, equiv_diam, extent]
    return geom


def compute_spatial_density_features(coords_um: np.ndarray) -> np.ndarray:
    """Compute neighbour counts within 25 and 50 um and nearest-neighbour distance capped at 200 um."""
    n = coords_um.shape[0]
    dens = np.zeros((n, 3), dtype=np.float32)
    if n < 2:
        return dens

    tree = cKDTree(coords_um.astype(np.float32))
    cnt25 = tree.query_ball_point(coords_um, r=25.0, return_length=True, workers=-1)
    cnt50 = tree.query_ball_point(coords_um, r=50.0, return_length=True, workers=-1)
    dists, _ = tree.query(coords_um, k=2, workers=-1)

    dens[:, 0] = np.maximum(np.asarray(cnt25, dtype=np.float32) - 1.0, 0.0)
    dens[:, 1] = np.maximum(np.asarray(cnt50, dtype=np.float32) - 1.0, 0.0)
    dens[:, 2] = np.asarray(dists[:, 1], dtype=np.float32).clip(max=200.0)
    return dens


def extract_stain_od_from_crops(crops_rgb: np.ndarray, inner_frac: float = 0.35) -> np.ndarray:
    """Extract five H&E optical density statistics from cell-centred RGB crops [N, H, W, 3]."""
    n, h, w, _ = crops_rgb.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    r_norm = np.sqrt(((yy - cy) / (0.5 * h)) ** 2 + ((xx - cx) / (0.5 * w)) ** 2)
    nuc_mask = r_norm <= inner_frac
    cyto_mask = (r_norm > inner_frac) & (r_norm <= min(0.80, inner_frac * 2.1))

    h_od, e_od = rgb_to_he_od(crops_rgb)
    h_nuc = h_od[:, nuc_mask]
    e_cyto = e_od[:, cyto_mask]

    h_mean = h_nuc.mean(axis=1)
    h_std = h_nuc.std(axis=1).clip(min=1e-6)
    h_skew = (((h_nuc - h_mean[:, None]) / h_std[:, None]) ** 3).mean(axis=1).clip(-5.0, 5.0)
    e_mean = e_cyto.mean(axis=1)
    e_std = e_cyto.std(axis=1)

    return np.stack([h_mean, h_std, h_skew, e_mean, e_std], axis=1).astype(np.float32)


def assemble_raw_morph_16d(
    geom_8d: np.ndarray,
    stain_5d: np.ndarray,
    density_3d: np.ndarray,
    *,
    zero_pad_luad_geom: bool = False,
) -> np.ndarray:
    """Combine [8D geometry | 5D stain OD | 3D spatial density] and log1p-transform skewed channels."""
    raw = np.concatenate([geom_8d, stain_5d, density_3d], axis=1).astype(np.float32)
    if zero_pad_luad_geom:
        raw[:, 1:8] = 0.0
    for col in (0, 1, 5, 6, 13, 14, 15):
        raw[:, col] = np.log1p(np.maximum(raw[:, col], 0.0))
    return raw.astype(np.float32)
