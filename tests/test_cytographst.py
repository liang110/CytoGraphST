"""Unit and integration tests for CytoGraphST model architecture, data tiling and LUAD runner."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cytographst.data.graph_builder import build_gene_coexpression_graph, build_physical_cell_graph, make_pyg_subgraph
from cytographst.data.h5_builder import save_slide_h5
from cytographst.data.nuclei_morph import (
    assemble_raw_morph_16d,
    compute_polygon_geometry_batch,
    compute_spatial_density_features,
    extract_stain_od_from_crops,
)
from cytographst.luad_runner import (
    N_GENES,
    PATIENTS,
    Fold,
    evaluate,
    fit,
    load_fields,
    load_trained_run,
    read_csv_records,
    select_checkpoint,
    smoke,
    step_lr,
    train_groups,
)
from cytographst.models import DualSpaceCytoGraphST
from prepare_luad_cache import build_luad_cache_from_h5, load_field_records

MANIFESTS = ROOT / "manifests/folds"


def test_dual_space_parameter_count_and_loss():
    model = DualSpaceCytoGraphST(N_GENES, torch.ones(N_GENES))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 5267055

    nb_model = DualSpaceCytoGraphST(N_GENES, torch.ones(N_GENES), head="nb")
    assert sum(p.numel() for p in nb_model.parameters() if p.requires_grad) == 5004770


def test_hybrid_gene_gcn_algebraic_folding():
    torch.manual_seed(42)
    n_genes = 128
    y_tr = np.abs(np.random.randn(60, n_genes)).astype(np.float32)
    adj, svd = build_gene_coexpression_graph(y_tr, topk=10, min_corr=0.1, d_gene=64, seed=42)
    model = DualSpaceCytoGraphST(n_genes, torch.ones(n_genes), svd_init=svd).eval()

    z = torch.randn(16, 256)
    with torch.no_grad():
        two_branch = model.decode(z, adj, folded=False)
        one_affine = model.decode(z, adj, folded=True)
    assert (two_branch["eta"] - one_affine["eta"]).abs().max().item() < 1e-5
    assert (two_branch["y_pred"] - one_affine["y_pred"]).abs().max().item() < 1e-5


def test_16d_morphology_and_60um_cell_graph():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 120.0, size=(24, 2)).astype(np.float32)
    crops = rng.integers(30, 235, size=(24, 32, 32, 3), dtype=np.uint8)
    geom = compute_polygon_geometry_batch([None] * 24)
    stain = extract_stain_od_from_crops(crops)
    dens = compute_spatial_density_features(coords)
    morph = assemble_raw_morph_16d(geom, stain, dens, zero_pad_luad_geom=True)
    assert morph.shape == (24, 16)
    assert np.allclose(morph[:, 1:8], 0.0)

    edge_index, edge_attr, dist = build_physical_cell_graph(coords, max_radius_um=60.0)
    assert edge_index.shape[0] == 2
    assert edge_attr.shape == (edge_index.shape[1], 19)
    assert float(dist.max()) <= 60.0 + 1e-5


def test_fold_splits_and_panel_masks():
    for k, patient in enumerate(PATIENTS):
        fold = Fold(MANIFESTS, patient)
        assert fold.valid == PATIENTS[(k + 1) % 4]
        assert set(fold.train) == set(PATIENTS) - {fold.test, fold.valid}
        with pytest.raises(ValueError, match="Disallowed donor role"):
            load_fields(Path(), fold, patient, "train")

    mask_rows = read_csv_records(MANIFESTS / "her2st_measured_mask.csv")
    assert len(mask_rows) == 36 * 785
    assert {(r["section"], r["gene"]) for r in mask_rows if r["measured"] == "0"} == {
        ("A4", "IGHG2"),
        ("F1", "SCGB2A2"),
    }
    assert len(read_csv_records(MANIFESTS / "luad_to_chuv.csv")) == 5001


def test_luad_study_fields():
    evaluation = []
    for patient in PATIENTS:
        fold = Fold(MANIFESTS, patient)
        path = MANIFESTS / f"{patient}_fold.json"
        fields = load_field_records(path, patient)
        assert len(fields) == 18
        assert all(r["nonempty"] == (r["reference_cells"] > 0) for r in fields)
        evaluation.extend(fields)
        valid = load_field_records(path, fold.valid, "evaluation")
        assert sum(r["reference_cells"] for r in valid) == fold.valid_core
        training = [load_field_records(path, p, "training") for p in fold.train]
        assert all(len(rows) == 60 for rows in training)
        assert sum(r["reference_cells"] for rows in training for r in rows) == fold.train_core
        for rows in [fields, *training]:
            assert [r["roi"] for r in rows] == sorted({r["roi"] for r in rows})
        with pytest.raises(ValueError, match="requires --field-set evaluation"):
            load_field_records(path, patient, "training")

    nonempty = [r for r in evaluation if r["nonempty"]]
    covered = [r for r in evaluation if r["covered"]]
    assert (len(evaluation), len(nonempty), len(covered)) == (72, 65, 55)
    assert sum(r["reference_cells"] for r in nonempty) == 39441
    assert sum(r["reference_cells"] for r in covered) == 35975


def test_luad_field_slicing(tmp_path: Path):
    # Origins are in registered slide coordinates. Both core and margin are half-open.
    xy = np.array([
        [39, 100], [40, 40], [100, 100], [419, 419], [420, 100], [479, 479], [100, 480],
        [150, 150], [200, 200], [250, 250],
    ])
    # Retain the cell at 10 µm². Exclude subthreshold and nonfinite areas inside the core.
    areas = np.array([30, 30, 10, 30, 30, 30, 30, 9.99, np.nan, np.inf])
    n = len(xy)
    h5 = tmp_path / "slide.h5"
    panel = tmp_path / "panel.csv"
    panel.write_text("gene\nG\n", encoding="utf-8")
    features = np.zeros((n, 1024), dtype=np.float16)
    save_slide_h5(
        h5, slide_id="P11", patient_id="P11", dataset_name="luad", mpp_original=0.2125,
        coords_um=xy, morph_raw=np.zeros((n, 16)), nuclear_area_um2=areas,
        feat_cell=features, feat_niche=features, feat_macro=features, gene_names=["G"],
        counts_csr=sparse.csr_matrix(np.arange(5, 5 + n)[:, None]),
    )
    fields = [
        dict(roi=57, x=100.0, y=100.0, covered=True, reference_cells=2),
        dict(roi=24, x=800.0, y=800.0, covered=False, reference_cells=0),
    ]
    cache = tmp_path / "cache"
    summary = build_luad_cache_from_h5(h5, cache, panel, field_records=fields)
    assert summary["fields"] == 2 and summary["core_cells"] == 2 and summary["covered_fields"] == 1
    assert summary["reference_count_mismatches"] == []
    assert read_csv_records(cache / "coverage.csv")[0] == {"roi": "24", "scored": "0", "covered": "false"}
    with np.load(cache / "locations.npz") as loc:
        np.testing.assert_array_equal(loc["xy"], xy[1:6])
        np.testing.assert_array_equal(loc["core"], [False, True, True, False, False])
        assert (loc["roi"] == 57).all()
    np.testing.assert_array_equal(sparse.load_npz(cache / "counts.npz").toarray().ravel(), [6, 7, 8, 9, 10])


def test_three_tier_checkpoint_selector():
    rows = [dict(epoch=9, pcc=1.0, wape=0.0)]
    assert select_checkpoint(rows, 0.38, 0.06) == (None, None)
    rows.append(dict(epoch=10, pcc=0.051, wape=0.40))
    rows.append(dict(epoch=11, pcc=0.054, wape=0.42))
    assert select_checkpoint(rows, 0.38, 0.06) == (rows[2], 3)
    rows.append(dict(epoch=12, pcc=0.061, wape=0.41))
    rows.append(dict(epoch=13, pcc=0.060, wape=0.39))
    assert select_checkpoint(rows, 0.38, 0.06) == (rows[4], 2)
    rows.append(dict(epoch=14, pcc=0.050, wape=0.38))
    rows.append(dict(epoch=15, pcc=0.050, wape=0.37))
    assert select_checkpoint(rows, 0.38, 0.06) == (rows[5], 1)
    assert step_lr(5) == pytest.approx(3.0e-4)
    assert step_lr(45) < step_lr(10)
    assert train_groups([0, 1, 2], [3, 4]) == [[0, 3], [1, 4, 2]]


def test_smoke_and_end_to_end_cache_training(tmp_path: Path):
    fold = Fold(MANIFESTS, "P11")
    res = smoke(fold, 42, "cpu")
    assert res["params"] == 5267055 and res["checks"]["grad_norm"] > 0

    panel_csv = MANIFESTS / "luad_panel.csv"
    genes = [r["gene"] for r in read_csv_records(panel_csv)]
    rng = np.random.default_rng(123)
    cache_root = tmp_path / "cache"

    for pid in PATIENTS:
        xs = np.linspace(10.0, 310.0, 4, dtype=np.float32)
        gx, gy = np.meshgrid(xs, xs)
        xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        n = len(xy)
        counts = rng.integers(0, 3, size=(n, N_GENES), dtype=np.int32)
        counts[:, :6] = 2
        h5_p = tmp_path / f"{pid}.h5"
        save_slide_h5(
            h5_p,
            slide_id=pid,
            patient_id=pid,
            dataset_name="luad",
            mpp_original=0.2125,
            coords_um=xy,
            morph_raw=rng.normal(size=(n, 16)).astype(np.float32),
            feat_cell=rng.normal(size=(n, 1024)).astype(np.float16),
            feat_niche=rng.normal(size=(n, 1024)).astype(np.float16),
            feat_macro=rng.normal(size=(n, 1024)).astype(np.float16),
            nuclear_area_um2=np.full(n, 30.0, dtype=np.float32),
            gene_names=genes,
            counts_csr=sparse.csr_matrix(counts),
        )
        summary = build_luad_cache_from_h5(h5_p, cache_root / pid, panel_csv)
        assert summary["covered_fields"] == 1 and summary["morph_standardized"] is False

    run_dir = tmp_path / "run_p11"
    meta = fit(fold, cache_root, run_dir, seed=42, device="cpu", priors_mode="estimate", max_epochs=2)
    assert meta["params"] == 5267055 and meta["selected_epoch"] == 2
    net, adj, morph_stats, median, _ = load_trained_run(fold, run_dir, seed=42)
    test_fields = load_fields(cache_root, fold, "P11", "test", morph_stats=morph_stats)
    scores = evaluate(net, test_fields, fold, "cpu", median=median, adj=adj)
    assert scores["core"] == 16 and scores["wape"] >= 0.0
