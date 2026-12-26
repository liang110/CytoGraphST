"""Tile a slide HDF5 feature store into 320 um cores + 60 um context margins for LUAD training and evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import sparse

from cytographst.data.h5_builder import load_slide_h5
from cytographst.data.nuclei_morph import compute_spatial_density_features


def load_panel_csv(panel_csv: Path) -> list[dict[str, str]]:
    with panel_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "gene" not in rows[0]:
        raise ValueError(f"Panel CSV must contain a 'gene' column: {panel_csv}")
    return rows


def check_4x4_coverage(core_xy: np.ndarray, x0: float, y0: float, core_um: float) -> bool:
    """Return True iff every cell of the 4x4 core subdivision contains at least one cell."""
    if len(core_xy) == 0:
        return False
    step = core_um / 4.0
    ix = np.clip(np.floor((core_xy[:, 0] - x0) / step).astype(np.int64), 0, 3)
    iy = np.clip(np.floor((core_xy[:, 1] - y0) / step).astype(np.int64), 0, 3)
    occupied = np.zeros((4, 4), dtype=bool)
    occupied[iy, ix] = True
    return bool(occupied.all())


def build_luad_cache_from_h5(
    h5_path: Path,
    out_dir: Path,
    panel_csv: Path,
    *,
    core_um: float = 320.0,
    halo_um: float = 60.0,
    min_counts: int = 5,
    max_fields: int | None = None,
    seed: int = 42,
    patient_id: str | None = None,
    zero_pad_luad_geom: bool | None = None,
    allow_missing_genes: bool = False,
) -> dict[str, object]:
    """Tile a slide HDF5 store into non-overlapping 320 um cores with 60 um context margins."""
    panel_rows = load_panel_csv(panel_csv)
    target_genes = [r["gene"] for r in panel_rows]
    n_panel = len(target_genes)
    if zero_pad_luad_geom is None:
        zero_pad_luad_geom = panel_csv.name.lower() == "luad_panel.csv"

    slide = load_slide_h5(h5_path)
    xy = slide.coords_um
    morph = slide.morph_raw.copy()
    if morph.ndim != 2 or morph.shape[1] != 16 or not np.isfinite(morph).all():
        raise ValueError(f"Expected finite [N, 16] morphology array in {h5_path}")

    raw_csr = slide.counts_csr
    raw_vals = raw_csr.data
    if raw_csr.nnz == 0 or not np.all(np.isfinite(raw_vals)) or raw_vals.min() < 0 or not np.all(raw_vals == np.floor(raw_vals)):
        raise ValueError(f"Expected finite nonnegative integer counts in {h5_path}")

    src_map = {g: idx for idx, g in enumerate(slide.gene_names)}
    missing_genes = [g for g in target_genes if g not in src_map]
    if missing_genes and not allow_missing_genes:
        raise ValueError(f"{len(missing_genes)}/{n_panel} panel genes missing from {h5_path}")
    src_cols = [src_map[g] for g in target_genes if g in src_map]
    dst_cols = [j for j, g in enumerate(target_genes) if g in src_map]

    raw_csc = raw_csr.tocsc()
    aligned = sparse.lil_matrix((len(xy), n_panel), dtype=np.float32)
    for s_col, d_col in zip(src_cols, dst_cols):
        aligned[:, d_col] = raw_csc[:, s_col]
    counts_full = aligned.tocsr()

    row_sums = np.asarray(counts_full.sum(axis=1)).ravel()
    keep = np.isfinite(xy).all(axis=1) & (row_sums >= float(min_counts))
    if not np.any(keep):
        raise ValueError(f"No cells passed min_counts >= {min_counts} in {h5_path}")

    xy = xy[keep]
    morph = morph[keep]
    fc = slide.feat_cell[keep]
    fn = slide.feat_niche[keep]
    fm = slide.feat_macro[keep]
    area = np.clip(slide.nuclear_area_um2[keep], 1.0, None).astype(np.float32)
    counts_full = counts_full[keep].tocsr()

    if zero_pad_luad_geom:
        morph[:, 0] = np.log1p(np.maximum(area, 0.0))
        morph[:, 1:8] = 0.0

    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    nx = max(1, int(np.ceil((x_max - x_min + 1e-6) / core_um)))
    ny = max(1, int(np.ceil((y_max - y_min + 1e-6) / core_um)))

    candidates = []
    roi_id = 0
    for iy in range(ny):
        y0, y1 = y_min + iy * core_um, y_min + (iy + 1) * core_um
        for ix in range(nx):
            x0, x1 = x_min + ix * core_um, x_min + (ix + 1) * core_um
            in_core = (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
            core_idx = np.flatnonzero(in_core)
            if len(core_idx) == 0:
                roi_id += 1
                continue
            in_win = (
                (xy[:, 0] >= x0 - halo_um)
                & (xy[:, 0] < x1 + halo_um)
                & (xy[:, 1] >= y0 - halo_um)
                & (xy[:, 1] < y1 + halo_um)
            )
            win_idx = np.flatnonzero(in_win)
            candidates.append((roi_id, win_idx, in_core[win_idx], check_4x4_coverage(xy[core_idx], x0, y0, core_um)))
            roi_id += 1

    if max_fields is not None and len(candidates) > max_fields:
        rng = np.random.default_rng(seed)
        cov = [c for c in candidates if c[3]]
        uncov = [c for c in candidates if not c[3]]
        if len(cov) >= max_fields:
            pick = np.sort(rng.choice(len(cov), size=max_fields, replace=False))
            candidates = [cov[int(i)] for i in pick]
        else:
            pick = np.sort(rng.choice(len(uncov), size=max_fields - len(cov), replace=False))
            candidates = cov + [uncov[int(i)] for i in pick]
        candidates.sort(key=lambda c: c[0])

    fc_l, fn_l, fm_l, morph_l, xy_l, area_l, core_l, roi_l, count_l, cov_rows = ([] for _ in range(10))
    for rid, win_idx, is_core, covered in candidates:
        w_xy = xy[win_idx]
        w_morph = morph[win_idx].copy()
        w_morph[:, 13:16] = np.log1p(np.maximum(compute_spatial_density_features(w_xy), 0.0))
        fc_l.append(fc[win_idx])
        fn_l.append(fn[win_idx])
        fm_l.append(fm[win_idx])
        morph_l.append(w_morph)
        xy_l.append(w_xy)
        area_l.append(area[win_idx])
        core_l.append(is_core)
        roi_l.append(np.full(len(win_idx), rid, dtype=np.int32))
        count_l.append(counts_full[win_idx])
        cov_rows.append((rid, int(is_core.sum()), covered))

    fc_cat = np.concatenate(fc_l, axis=0).astype(np.float32)
    fn_cat = np.concatenate(fn_l, axis=0).astype(np.float32)
    fm_cat = np.concatenate(fm_l, axis=0).astype(np.float32)
    morph_cat = np.concatenate(morph_l, axis=0).astype(np.float32)
    xy_cat = np.concatenate(xy_l, axis=0).astype(np.float32)
    area_cat = np.concatenate(area_l, axis=0).astype(np.float32)
    core_cat = np.concatenate(core_l, axis=0).astype(bool)
    roi_cat = np.concatenate(roi_l, axis=0).astype(np.int32)
    counts_cat = sparse.vstack(count_l, format="csr")
    if counts_cat.data.max() > np.iinfo(np.int16).max:
        raise ValueError("Transcript count exceeds int16 range")
    counts_cat.data = counts_cat.data.astype(np.int16)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "features.npz", fc=fc_cat, fn=fn_cat, fm=fm_cat, morph=morph_cat, xy=xy_cat, area=area_cat, core=core_cat, roi=roi_cat)
    np.savez(out_dir / "locations.npz", xy=xy_cat, core=core_cat, roi=roi_cat)
    sparse.save_npz(out_dir / "counts.npz", counts_cat)

    with (out_dir / "panel.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(panel_rows[0].keys()))
        w.writeheader()
        w.writerows(panel_rows)

    with (out_dir / "coverage.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["roi", "scored", "covered"])
        for rid, n_sc, cov_flag in cov_rows:
            w.writerow([rid, n_sc, "true" if cov_flag else "false"])

    donor_id = str(patient_id if patient_id is not None else slide.patient_id)
    summary = dict(
        patient_id=donor_id,
        slide_id=slide.slide_id,
        morph_standardized=False,
        fields=len(cov_rows),
        covered_fields=sum(1 for _, _, c in cov_rows if c),
        core_cells=int(core_cat.sum()),
        window_nodes=int(len(core_cat)),
        panel_genes=n_panel,
    )
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare per-donor 320 um field caches for LUAD dual-space training")
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--panel-csv", type=Path, default=ROOT / "manifests/folds/luad_panel.csv")
    parser.add_argument("--patient-id", type=str, default=None)
    parser.add_argument("--core-um", type=float, default=320.0)
    parser.add_argument("--halo-um", type=float, default=60.0)
    parser.add_argument("--min-counts", type=int, default=5)
    parser.add_argument("--max-fields", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-genes", action="store_true")
    args = parser.parse_args()

    summary = build_luad_cache_from_h5(
        h5_path=args.h5,
        out_dir=args.out_dir,
        panel_csv=args.panel_csv,
        core_um=args.core_um,
        halo_um=args.halo_um,
        min_counts=args.min_counts,
        max_fields=args.max_fields,
        seed=args.seed,
        patient_id=args.patient_id,
        allow_missing_genes=args.allow_missing_genes,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
