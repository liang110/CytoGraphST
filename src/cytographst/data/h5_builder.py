"""Minimal HDF5 slide feature store for precomputed Phikon-v2 embeddings, raw 16D descriptors and counts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
import scipy.sparse as sp


@dataclass
class SlideFeatures:
    slide_id: str
    patient_id: str
    dataset_name: str
    mpp_original: float
    coords_um: np.ndarray
    morph_raw: np.ndarray
    feat_cell: np.ndarray
    feat_niche: np.ndarray
    feat_macro: np.ndarray
    nuclear_area_um2: np.ndarray
    gene_names: list[str]
    counts_csr: sp.csr_matrix


def save_slide_h5(
    out_path: str | Path,
    *,
    slide_id: str,
    patient_id: str,
    dataset_name: str,
    mpp_original: float,
    coords_um: np.ndarray,
    morph_raw: np.ndarray,
    feat_cell: np.ndarray,
    feat_niche: np.ndarray,
    feat_macro: np.ndarray,
    nuclear_area_um2: np.ndarray,
    gene_names: list[str],
    counts_csr: sp.spmatrix,
    scale_mode: str = "per_cell",
) -> Path:
    """Save registered physical coordinates, tri-scale embeddings, raw 16D descriptors and integer counts."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csr = counts_csr.tocsr()

    with h5py.File(out_path, "w") as f:
        f.attrs["slide_id"] = str(slide_id)
        f.attrs["patient_id"] = str(patient_id)
        f.attrs["dataset_name"] = str(dataset_name)
        f.attrs["encoder_name"] = "phikon_v2"
        f.attrs["mpp_original"] = float(mpp_original)
        f.attrs["scale_mode"] = str(scale_mode)

        grp_c = f.create_group("cells")
        grp_c.create_dataset("coords_um", data=np.asarray(coords_um, dtype=np.float32))
        grp_c.create_dataset("morph_raw", data=np.asarray(morph_raw, dtype=np.float32))
        grp_c.create_dataset("feat_cell", data=np.asarray(feat_cell, dtype=np.float16), compression="lzf")
        grp_c.create_dataset("feat_niche", data=np.asarray(feat_niche, dtype=np.float16), compression="lzf")
        grp_c.create_dataset("feat_macro", data=np.asarray(feat_macro, dtype=np.float16), compression="lzf")
        grp_c.create_dataset("nuclear_area_um2", data=np.asarray(nuclear_area_um2, dtype=np.float32))

        grp_e = f.create_group("expression")
        dt_str = h5py.string_dtype(encoding="utf-8")
        grp_e.create_dataset("gene_names", data=np.asarray(gene_names, dtype=object), dtype=dt_str)
        grp_csr = grp_e.create_group("counts_csr")
        grp_csr.create_dataset("data", data=csr.data.astype(np.float32), compression="lzf")
        grp_csr.create_dataset("indices", data=csr.indices.astype(np.int32), compression="lzf")
        grp_csr.create_dataset("indptr", data=csr.indptr.astype(np.int64))
        grp_csr.attrs["shape"] = csr.shape

    return out_path


def load_slide_h5(h5_path: str | Path) -> SlideFeatures:
    """Load an HDF5 slide feature store written by save_slide_h5."""
    with h5py.File(h5_path, "r") as f:
        attrs = dict(f.attrs)
        grp_c = f["cells"]
        grp_e = f["expression"]
        grp_csr = grp_e["counts_csr"]
        raw_genes = [
            g.decode("utf-8") if isinstance(g, (bytes, bytearray)) else str(g)
            for g in grp_e["gene_names"][:]
        ]
        raw_csr = sp.csr_matrix(
            (grp_csr["data"][:], grp_csr["indices"][:], grp_csr["indptr"][:]),
            shape=tuple(int(v) for v in grp_csr.attrs["shape"]),
        )
        return SlideFeatures(
            slide_id=str(attrs.get("slide_id", Path(h5_path).stem)),
            patient_id=str(attrs.get("patient_id", Path(h5_path).stem)),
            dataset_name=str(attrs.get("dataset_name", "xenium")),
            mpp_original=float(attrs.get("mpp_original", 0.2125)),
            coords_um=np.asarray(grp_c["coords_um"][:], dtype=np.float32),
            morph_raw=np.asarray(grp_c["morph_raw"][:], dtype=np.float32),
            feat_cell=np.asarray(grp_c["feat_cell"][:], dtype=np.float32),
            feat_niche=np.asarray(grp_c["feat_niche"][:], dtype=np.float32),
            feat_macro=np.asarray(grp_c["feat_macro"][:], dtype=np.float32),
            nuclear_area_um2=np.asarray(grp_c["nuclear_area_um2"][:], dtype=np.float32),
            gene_names=raw_genes,
            counts_csr=raw_csr,
        )
