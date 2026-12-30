"""Extract registered Xenium coordinates, raw 16D descriptors and three-scale Phikon-v2 embeddings to HDF5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from cytographst.data.h5_builder import save_slide_h5
from cytographst.data.nuclei_morph import (
    assemble_raw_morph_16d,
    compute_polygon_geometry_batch,
    compute_spatial_density_features,
)
from cytographst.data.phikon_extractor import extract_triscale_phikon_features


def load_xenium_matrix(h5_path: Path) -> tuple[list[str], list[str], sp.csr_matrix]:
    """Read cell barcodes, gene names and cell-by-gene counts from Xenium cell_feature_matrix.h5."""
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        barcodes = [b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else str(b) for b in grp["barcodes"][:]]
        fgrp = grp["features"]
        names = [n.decode("utf-8") if isinstance(n, (bytes, bytearray)) else str(n) for n in fgrp["name"][:]]
        ftypes = [
            t.decode("utf-8") if isinstance(t, (bytes, bytearray)) else str(t)
            for t in fgrp["feature_type"][:]
        ]
        shape = tuple(int(v) for v in grp["shape"][:])
        # Xenium stores features in rows and cells in columns.
        mat_fc = sp.csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape)
        mat_cf = mat_fc.T.tocsr()
    gene_idx = [i for i, ft in enumerate(ftypes) if ft == "Gene Expression"]
    return barcodes, [names[i] for i in gene_idx], mat_cf[:, gene_idx].tocsr()


def transform_xenium_to_he_um(coords_um: np.ndarray, align_3x3: np.ndarray, xenium_mpp: float) -> tuple[np.ndarray, float]:
    scale = float(np.hypot(align_3x3[0, 0], align_3x3[1, 0]))
    he_mpp = xenium_mpp * scale
    dapi_px = coords_um.astype(np.float64) / xenium_mpp
    homog = np.concatenate([dapi_px, np.ones((len(dapi_px), 1), dtype=np.float64)], axis=1)
    he_px = (homog @ np.linalg.inv(align_3x3).T)[:, :2]
    return (he_px * he_mpp).astype(np.float32), he_mpp


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract tri-scale Phikon-v2 embeddings and raw 16D descriptors to HDF5")
    parser.add_argument("--slide-dir", type=Path, required=True, help="Directory with he_image.ome.tif and outs/")
    parser.add_argument("--slide-id", type=str, required=True)
    parser.add_argument("--patient-id", type=str, required=True)
    parser.add_argument("--dataset-name", type=str, default="luad")
    parser.add_argument("--he-mpp", type=float, default=0.2125)
    parser.add_argument("--min-counts", type=int, default=5)
    parser.add_argument("--min-area-um2", type=float, default=10.0)
    parser.add_argument("--zero-pad-shape", action="store_true", help="Retain log1p nuclear area and zero-pad shape channels 1..7")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--phikon-revision", default=None, help="Hugging Face commit, tag or branch for Phikon-v2")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out-h5", type=Path, required=True)
    args = parser.parse_args()

    sdir = args.slide_dir
    outs = sdir / "outs" if (sdir / "outs").is_dir() else sdir
    xenium_mpp = 0.2125
    if (outs / "experiment.xenium").is_file():
        xenium_mpp = float(json.loads((outs / "experiment.xenium").read_text(encoding="utf-8")).get("pixel_size", 0.2125))

    cell_ids, gene_names, raw_csr = load_xenium_matrix(outs / "cell_feature_matrix.h5")
    cells_df = (
        pd.read_parquet(outs / "cells.parquet")
        if (outs / "cells.parquet").is_file()
        else pd.read_csv(outs / "cells.csv.gz")
    )
    cells_df["cell_id"] = cells_df["cell_id"].astype(str)
    by_id = cells_df.set_index("cell_id")
    keep_rows = [i for i, cid in enumerate(cell_ids) if cid in by_id.index]
    kept_ids = [cell_ids[i] for i in keep_rows]
    raw_csr = raw_csr[keep_rows].tocsr()
    sub_df = by_id.loc[kept_ids].reset_index()

    totals = np.asarray(raw_csr.sum(axis=1)).ravel()
    areas = sub_df["nucleus_area"].to_numpy(dtype=np.float32)
    qc = np.isfinite(areas) & (areas >= args.min_area_um2) & (totals >= args.min_counts)
    sub_df = sub_df.loc[qc].reset_index(drop=True)
    raw_csr = raw_csr[qc].tocsr()
    areas = areas[qc]
    coords_um = sub_df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)

    align_cands = sorted(sdir.glob("*he_imagealignment.csv"))
    he_mpp = args.he_mpp
    if align_cands:
        mat = np.loadtxt(align_cands[0], delimiter=",", dtype=np.float64)
        coords_um, he_mpp = transform_xenium_to_he_um(coords_um, mat, xenium_mpp)

    he_cands = sorted(sdir.glob("*he_image*.tif*"))
    if not he_cands:
        raise FileNotFoundError(f"No H&E TIFF image found in {sdir}")

    extracted = extract_triscale_phikon_features(
        he_cands[0],
        coords_um,
        mpp=he_mpp,
        batch_size=args.batch_size,
        device=args.device,
        revision=args.phikon_revision,
    )
    geom_8d = compute_polygon_geometry_batch([None] * len(coords_um))
    geom_8d[:, 0] = areas
    dens_3d = compute_spatial_density_features(coords_um)
    morph_raw = assemble_raw_morph_16d(
        geom_8d,
        extracted["stain_5d"],
        dens_3d,
        zero_pad_luad_geom=args.zero_pad_shape or ("luad" in args.dataset_name.lower()),
    )

    save_slide_h5(
        args.out_h5,
        slide_id=args.slide_id,
        patient_id=args.patient_id,
        dataset_name=args.dataset_name,
        mpp_original=he_mpp,
        coords_um=coords_um,
        morph_raw=morph_raw,
        feat_cell=extracted["feat_cell"],
        feat_niche=extracted["feat_niche"],
        feat_macro=extracted["feat_macro"],
        nuclear_area_um2=areas,
        gene_names=gene_names,
        counts_csr=raw_csr,
    )
    print(f"Saved {len(coords_um)} QC-passed cells and {len(gene_names)} genes to {args.out_h5}")


if __name__ == "__main__":
    main()
