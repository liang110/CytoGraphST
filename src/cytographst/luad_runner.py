"""Feature-level 4-fold LUAD training, three-tier checkpoint selection and evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy import sparse
import torch
from torch_geometric.data import Batch

from cytographst.data.graph_builder import build_gene_coexpression_graph, make_pyg_subgraph
from cytographst.models import DualSpaceCytoGraphST

PATIENTS = ("P11", "P17", "P19", "P24")
SEEDS = (42, 123, 2026)
FEATURES = {"fc", "fn", "fm", "morph", "xy", "area", "core", "roi"}
N_GENES = 5101


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv_records(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_checkpoint(history: list[dict[str, float]], wape_ceiling: float, pcc_floor_anchor: float):
    """Three-tier validation selector from epoch 10 with earliest-epoch tie breaking."""
    if not math.isfinite(wape_ceiling) or not math.isfinite(pcc_floor_anchor):
        raise ValueError("Nonfinite validation selection threshold")
    candidates = [r for r in history if r["epoch"] >= 10]
    if not candidates:
        return None, None
    if not all(math.isfinite(r[k]) for r in candidates for k in ("pcc", "wape")):
        raise ValueError("Nonfinite validation metric")
    tier1 = [r for r in candidates if r["wape"] <= wape_ceiling]
    if tier1:
        return max(tier1, key=lambda r: (r["pcc"], -r["epoch"])), 1
    tier2 = [r for r in candidates if r["pcc"] >= pcc_floor_anchor - 0.002]
    if tier2:
        return min(tier2, key=lambda r: (r["wape"], r["epoch"])), 2
    return max(candidates, key=lambda r: (r["pcc"], -r["epoch"])), 3


def step_lr(epoch: int) -> float:
    if epoch <= 5:
        return 3.0e-4 * epoch / 5.0
    return 1.0e-6 + 0.5 * (3.0e-4 - 1.0e-6) * (1.0 + math.cos(math.pi * (epoch - 6) / 40.0))


class Fold:
    """Four-patient cyclic LUAD fold contract (2 train, 1 validation, 1 test)."""

    def __init__(self, manifests_dir: str | Path, test_patient: str) -> None:
        self.root = Path(manifests_dir)
        self.test = test_patient
        splits = read_csv_records(self.root / "luad_splits.csv")
        (entry,) = [r for r in splits if r["test"] == test_patient]
        self.train = (entry["train_1"], entry["train_2"])
        self.valid = entry["validation"]
        if set((*self.train, self.valid, test_patient)) != set(PATIENTS):
            raise ValueError("Patient overlap in fold split")
        self.anchor = min(float(entry["affine_val_wape"]), float(entry["prior_fit_wape"])) + 0.005
        self.log_pcc = float(entry["graph_pcc"])
        if abs(float(entry["anchor"]) - self.anchor) > 1e-12:
            raise ValueError("Inconsistent WAPE ceiling")
        self.meta = json.loads((self.root / f"{test_patient}_fold.json").read_text(encoding="utf-8"))
        if (
            self.meta["test"] != test_patient
            or tuple(self.meta["train"]) != self.train
            or self.meta["validation"] != self.valid
        ):
            raise ValueError("Fold metadata split mismatch")
        self.stats = self.meta["stats"]
        self.median = float(self.stats["median"])
        self.train_core = int(entry["train_core"])
        self.valid_core = int(entry["validation_core"])
        with np.load(self.root / f"{test_patient}_prior.npz", allow_pickle=False) as f:
            self.adj = torch.sparse_coo_tensor(
                torch.from_numpy(f["index"]),
                torch.from_numpy(f["value"]),
                (N_GENES, N_GENES),
            ).coalesce()
            self.svd = torch.from_numpy(f["svd"])
            self.mu = torch.from_numpy(f["mu"])
        if self.svd.shape != (N_GENES, 64) or self.mu.shape != (N_GENES,):
            raise ValueError("Invalid fold gene prior dimensions")

    def model(self, seed: int, xmax: torch.Tensor | None = None) -> DualSpaceCytoGraphST:
        set_seed(seed)
        net = DualSpaceCytoGraphST(N_GENES, self.mu, gene_max=xmax, svd_init=self.svd)
        if sum(p.numel() for p in net.parameters()) != 5267055:
            raise ValueError("Unexpected parameter count")
        return net


@dataclass
class Field:
    graph: object
    rows: np.ndarray
    roi: int
    raw: object
    covered: bool


def _load_donor_cache(cache_root: str | Path, fold: Fold, patient: str, role: str):
    allowed = {"train": fold.train, "validation": (fold.valid,), "test": (fold.test,)}
    if patient not in allowed[role]:
        raise ValueError(f"Disallowed donor role: {patient} for {role}")
    donor_dir = Path(cache_root) / patient
    feat_path = donor_dir / "features.npz"
    loc_path = donor_dir / "locations.npz"
    counts_path = donor_dir / "counts.npz"
    panel_path = donor_dir / "panel.csv"
    cov_path = donor_dir / "coverage.csv"
    meta_path = donor_dir / "meta.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    if meta is not None and meta.get("morph_standardized") is True:
        raise ValueError(f"Cache for '{patient}' contains pre-standardized morphology; expected raw descriptors")
    if meta is not None and meta.get("patient_id") is not None and str(meta["patient_id"]) != patient:
        raise ValueError(f"Cache patient_id '{meta['patient_id']}' does not match '{patient}'")

    with np.load(feat_path, allow_pickle=False) as f:
        if set(f.files) != FEATURES:
            raise ValueError("Cache features.npz must contain the eight declared arrays")
        x = dict(f)
    if not np.isfinite(x["morph"]).all():
        raise ValueError(f"Nonfinite morphology descriptors in {feat_path}")
    with np.load(loc_path, allow_pickle=False) as loc:
        for col in ("xy", "core", "roi"):
            if not np.array_equal(x[col], loc[col]):
                raise ValueError(f"Misaligned location array: {col}")
    if read_csv_records(panel_path) != read_csv_records(fold.root / "luad_panel.csv"):
        raise ValueError("Gene panel order mismatch against luad_panel.csv")
    raw = sparse.load_npz(counts_path).tocsr()
    if (
        raw.shape != (len(x["core"]), N_GENES)
        or not raw.nnz
        or raw.data.min() < 0
        or not np.array_equal(raw.data, raw.data.astype("i2"))
    ):
        raise ValueError("Counts must be aligned nonnegative int16 values")
    cov = {int(r["roi"]): r for r in read_csv_records(cov_path)}
    return x, raw, cov


def load_fields(
    cache_root: str | Path,
    fold: Fold,
    patient: str,
    role: str,
    donor_idx: int = 0,
    *,
    morph_stats: dict[str, list[float]] | None = None,
) -> list[Field]:
    x, raw, cov = _load_donor_cache(cache_root, fold, patient, role)
    stats = fold.stats if morph_stats is None else morph_stats
    m = np.clip((x["morph"] - np.array(stats["mean"])) / np.array(stats["sd"]), -6.0, 6.0).astype("f4")
    fields: list[Field] = []
    for region in np.unique(x["roi"]):
        ii = np.flatnonzero(x["roi"] == region)
        rows = ii[x["core"][ii]]
        if int(cov[int(region)]["scored"]) != len(rows):
            raise ValueError("Field core cell count mismatch against coverage.csv")
        if not len(rows):
            continue
        graph = make_pyg_subgraph(
            x["fc"][ii],
            x["fn"][ii],
            x["fm"][ii],
            m[ii],
            x["xy"][ii],
            x["core"][ii],
            slide_int_id=donor_idx,
            nuclear_area_um2=x["area"][ii],
        )
        fields.append(Field(graph, rows, int(region), raw[rows], cov[int(region)]["covered"].lower() == "true"))
    if not np.array_equal(np.sort(np.concatenate([f.rows for f in fields])), np.flatnonzero(x["core"])):
        raise ValueError("Core cells must partition across nonempty fields")
    return fields


def measured_log_abundance(raw_csr, median: float) -> np.ndarray:
    x = raw_csr.astype("f4").toarray()
    size = x.sum(axis=1)
    if len(x) == 0 or size.min() < 5:
        raise ValueError("Cell QC failed: minimum positive count < 5")
    x *= (median / size)[:, None]
    return np.log1p(x, out=x)


def estimate_fold_priors(cache_root: str | Path, fold: Fold, *, seed: int = 42) -> dict[str, object]:
    """Estimate training-fold morphology statistics, library median M, gene coexpression graph and 64D SVD."""
    core_morphs, core_raws = [], []
    for patient in fold.train:
        x, raw, cov = _load_donor_cache(cache_root, fold, patient, "train")
        donor_rows = []
        for region in np.unique(x["roi"]):
            ii = np.flatnonzero(x["roi"] == region)
            rows = ii[x["core"][ii]]
            if int(cov[int(region)]["scored"]) != len(rows):
                raise ValueError("Field core count mismatch")
            if len(rows):
                donor_rows.append(rows)
        if donor_rows:
            cat_rows = np.concatenate(donor_rows)
            core_morphs.append(x["morph"][cat_rows])
            core_raws.append(raw[cat_rows])

    if not core_morphs:
        raise ValueError("No training core cells found")

    morph_train = np.concatenate(core_morphs, axis=0).astype(np.float64)
    mean = morph_train.mean(axis=0)
    sd = morph_train.std(axis=0)
    const = sd < 1e-6
    morph_stats = {
        "mean": np.where(const, 0.0, mean).tolist(),
        "sd": np.where(const, 1.0, sd).tolist(),
    }

    raw_train = sparse.vstack(core_raws, format="csr")
    sizes = np.asarray(raw_train.sum(axis=1)).ravel().astype(np.float64)
    median = float(np.median(sizes))
    y_train = measured_log_abundance(raw_train, median)
    lin_train = np.expm1(y_train)
    mu = torch.from_numpy(lin_train.mean(axis=0, dtype=np.float64))
    xmax = torch.from_numpy(lin_train.max(axis=0).astype(np.float32))
    adj, svd = build_gene_coexpression_graph(y_train, topk=15, min_corr=0.20, d_gene=64, seed=seed)
    adj_c = adj.coalesce()
    return dict(
        morph_stats=morph_stats,
        median=median,
        mu=mu,
        xmax=xmax,
        adj=adj_c,
        adj_index=adj_c.indices().numpy(),
        adj_value=adj_c.values().numpy(),
        svd=svd,
    )


def train_groups(left: list, right: list) -> list[list]:
    order = [bank[i] for i in range(max(len(left), len(right))) for bank in (left, right) if i < len(bank)]
    chunks = [order[j : j + 2] for j in range(0, len(order), 2)]
    if len(chunks) >= 2 and len(chunks[-1]) == 1:
        chunks[-2].extend(chunks.pop())
    return chunks


def inference_groups(fields: list[Field]):
    chunk, n = [], 0
    for f in fields:
        if chunk and (len(chunk) == 5 or n + f.graph.num_nodes > 2400):
            yield chunk
            chunk, n = [], 0
        chunk.append(f)
        n += f.graph.num_nodes
    if chunk:
        yield chunk


def pack(group: list[Field], median: float, device: str):
    b = Batch.from_data_list([f.graph for f in group]).to(device)
    raw = sparse.vstack([f.raw for f in group], format="csr")
    if int(b.core_mask.sum()) != raw.shape[0]:
        raise ValueError("Core mask count mismatch against target rows")
    owner = b.batch[b.core_mask]
    w = torch.nn.functional.one_hot(owner, len(group)).T.float()
    y = torch.from_numpy(measured_log_abundance(raw, median)).to(device)
    return b, y, torch.from_numpy(raw.toarray().astype("i2")).to(device), w


def pcc_by_gene(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    a = x - x.mean(0)
    b = y - y.mean(0)
    aa = a.square().sum(0)
    bb = b.square().sum(0)
    keep = (aa > len(y) * 1.0e-24) & (bb > len(y) * 1.0e-24) & (x.amax(0) > x.amin(0)) & (y.amax(0) > y.amin(0))
    return torch.where(keep, (a * b).sum(0) * (aa * bb).clamp_min(1.0e-32).rsqrt(), 0.0)


@torch.inference_mode()
def evaluate(
    net: DualSpaceCytoGraphST,
    fields: list[Field],
    fold: Fold,
    device: str,
    *,
    validation: bool = False,
    median: float | None = None,
    adj: torch.Tensor | None = None,
) -> dict[str, float]:
    net.eval()
    adj_dev = (fold.adj if adj is None else adj).to(device)
    med = float(fold.median if median is None else median)
    predictions, targets = [], []
    for group in inference_groups(fields):
        batch, y, _, _ = pack(group, med, device)
        predictions.append(net(batch, adj_dev)["x_pred"])
        targets.append(y)
    x, y = torch.cat(predictions), torch.cat(targets)
    if not torch.isfinite(x).all() or x.min() < 0:
        raise ValueError("Invalid nonnegative abundance predictions")
    roi = np.concatenate([np.full(len(f.rows), f.roi) for f in fields])
    covered_rois = [f.roi for f in fields if f.covered]
    if not covered_rois:
        raise ValueError("No covered evaluation fields available")
    w_mat = torch.as_tensor(np.asarray(covered_rois)[:, None] == roi[None, :], device=device, dtype=x.dtype)
    pc = pcc_by_gene(x.log1p(), y)
    t = w_mat @ y.expm1()
    err = w_mat @ x - t
    result = dict(
        pcc=pc.mean().item(),
        wape=(err.abs().sum() / t.sum()).item(),
        bias=(err.sum() / t.sum()).item(),
    )
    if not validation:
        r = x * (med / x.sum(1, keepdim=True).clamp_min(1e-15))
        raw = torch.from_numpy(sparse.vstack([f.raw for f in fields]).toarray()).to(device).float()
        c_mat = w_mat @ raw
        result.update(
            core=len(x),
            fields=len(covered_rois),
            svg50=pc[fold.meta["svg"]].mean().item(),
            row_wape=((w_mat @ r - t).abs().sum() / t.sum()).item(),
            raw_wape=((w_mat @ x - c_mat).abs().sum() / c_mat.sum()).item(),
        )
    return result


def training_step(
    net: DualSpaceCytoGraphST,
    adj: torch.Tensor,
    pack_tuple,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    device: str,
    median: float,
) -> dict[str, float]:
    net.train()
    b, y, raw, w = pack_tuple
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device, enabled=device == "cuda", dtype=torch.bfloat16):
        out = net(b, adj)
    terms = net.compute_losses(out, y, raw, w, median, epoch, w_nll=0.75, w_wape=0.12, nll_sample_size=512)
    terms["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"grad_norm": float(norm), **{k: v.detach().item() for k, v in terms.items()}}


def fit(
    fold: Fold,
    cache_root: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    device: str = "cpu",
    *,
    priors_mode: str = "estimate",
    wape_ceiling: float | None = None,
    pcc_floor_anchor: float | None = None,
    max_epochs: int = 45,
) -> dict[str, object]:
    """Train DualSpaceCytoGraphST on one LUAD fold without accessing held-out test expression."""
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA training requires BF16 support")
    if priors_mode not in ("estimate", "fold_manifest"):
        raise ValueError("priors_mode must be 'estimate' or 'fold_manifest'")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    if priors_mode == "estimate":
        priors = estimate_fold_priors(cache_root, fold, seed=seed)
        morph_stats = priors["morph_stats"]
        train_median = float(priors["median"])
        train_adj = priors["adj"]
        banks = [load_fields(cache_root, fold, p, "train", i, morph_stats=morph_stats) for i, p in enumerate(fold.train)]
        valid = load_fields(cache_root, fold, fold.valid, "validation", morph_stats=morph_stats)
        set_seed(seed)
        net = DualSpaceCytoGraphST(N_GENES, priors["mu"], gene_max=priors["xmax"], svd_init=priors["svd"]).to(device)
        np.savez(
            output / "fold_priors.npz",
            index=priors["adj_index"],
            value=priors["adj_value"],
            svd=priors["svd"].numpy(),
            mu=priors["mu"].numpy(),
            xmax=priors["xmax"].numpy(),
            morph_mean=np.asarray(morph_stats["mean"], dtype=np.float64),
            morph_sd=np.asarray(morph_stats["sd"], dtype=np.float64),
            median=np.asarray(train_median, dtype=np.float64),
        )
    else:
        morph_stats = fold.stats
        train_adj = fold.adj
        banks = [load_fields(cache_root, fold, p, "train", i, morph_stats=morph_stats) for i, p in enumerate(fold.train)]
        valid = load_fields(cache_root, fold, fold.valid, "validation", morph_stats=morph_stats)
        train_sizes = [float(v) for bank in banks for field in bank for v in np.asarray(field.raw.sum(1)).ravel()]
        train_median = float(np.median(train_sizes))
        high = np.zeros(N_GENES, dtype="f4")
        for bank in banks:
            for field in bank:
                np.maximum(high, measured_log_abundance(field.raw, train_median).max(0), out=high)
        net = fold.model(seed, torch.from_numpy(np.expm1(high))).to(device)

    use_wape = fold.anchor if wape_ceiling is None else float(wape_ceiling)
    use_pcc = fold.log_pcc if pcc_floor_anchor is None else float(pcc_floor_anchor)
    min_ep = min(10, int(max_epochs))

    adj = train_adj.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.0e-4, weight_decay=3.0e-4, fused=device == "cuda")
    groups = train_groups(*banks)
    set_seed(seed)
    hist: list[dict[str, float]] = []
    best, tier = None, None

    for epoch in range(1, int(max_epochs) + 1):
        lr = step_lr(epoch)
        opt.param_groups[0]["lr"] = lr
        order = np.random.default_rng(seed * 100 + epoch).permutation(len(groups))
        terms = [training_step(net, adj, pack(groups[i], train_median, device), opt, epoch, device, train_median) for i in order]
        scores = evaluate(net, valid, fold, device, validation=True, median=train_median, adj=adj)
        row = dict(
            epoch=epoch,
            lr=lr,
            **scores,
            **{"train_" + k: float(np.mean([v[k] for v in terms])) for k in terms[0]},
        )
        hist.append(row)
        if max_epochs < 10:
            cands = [r for r in hist if r["epoch"] >= min_ep]
            best, tier = (max(cands, key=lambda r: (r["pcc"], -r["epoch"])), 1) if cands else (None, None)
        else:
            best, tier = select_checkpoint(hist, use_wape, use_pcc)
        write_json(output / "history.json", hist)
        if best is row:
            torch.save(net.state_dict(), output / "model.pt")
        if best is not None and epoch - best["epoch"] >= 12:
            break

    meta = dict(
        test=fold.test,
        train=list(fold.train),
        validation=fold.valid,
        seed=seed,
        params=5267055,
        priors_mode=priors_mode,
        median=train_median,
        epochs_run=len(hist),
        selected_epoch=best["epoch"],
        tier=tier,
        best=best,
    )
    write_json(output / "run.json", meta)
    return meta


def load_trained_run(fold: Fold, run_dir: str | Path, seed: int):
    path = Path(run_dir)
    data = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if data["test"] != fold.test or data["seed"] != seed or data["params"] != 5267055:
        raise ValueError("Run metadata mismatch")
    if data.get("priors_mode") == "estimate":
        with np.load(path / "fold_priors.npz", allow_pickle=False) as f:
            adj = torch.sparse_coo_tensor(
                torch.from_numpy(f["index"]),
                torch.from_numpy(f["value"]),
                (N_GENES, N_GENES),
            ).coalesce()
            svd = torch.from_numpy(f["svd"])
            mu = torch.from_numpy(f["mu"])
            xmax = torch.from_numpy(f["xmax"])
            morph_stats = {"mean": f["morph_mean"].tolist(), "sd": f["morph_sd"].tolist()}
            median = float(f["median"])
        set_seed(seed)
        net = DualSpaceCytoGraphST(N_GENES, mu, gene_max=xmax, svd_init=svd)
    else:
        net = fold.model(seed)
        adj = fold.adj
        morph_stats = fold.stats
        median = float(data.get("median", fold.median))
    net.load_state_dict(torch.load(path / "model.pt", weights_only=True, map_location="cpu"), strict=True)
    return net, adj, morph_stats, median, data


def smoke(fold: Fold, seed: int = 42, device: str = "cpu") -> dict[str, object]:
    """Run one synthetic two-field gradient update and three-tier selection check."""
    set_seed(seed)
    groups = []
    for n in (10, 14):
        core = np.arange(n) >= 2
        views = [np.random.randn(n, 1024).astype("f4") for _ in range(3)]
        g = make_pyg_subgraph(
            *views,
            np.random.randn(n, 16).astype("f4"),
            np.random.rand(n, 2).astype("f4") * 15.0,
            core,
            0,
            nuclear_area_um2=np.full(n, 50.0, dtype="f4"),
        )
        counts = np.random.poisson(0.15, (n - 2, N_GENES))
        counts[:, :10] += 1
        raw = sparse.csr_matrix(counts)
        groups.append(Field(g, np.flatnonzero(core), len(groups), raw, True))
    net = fold.model(seed, torch.full_like(fold.mu, 10.0)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=step_lr(1), weight_decay=3.0e-4)
    before = net.phi.detach().clone()
    result = training_step(net, fold.adj.to(device), pack(groups, fold.median, device), opt, 1, device, fold.median)
    if torch.equal(before, net.phi) or not all(math.isfinite(v) for v in result.values()):
        raise RuntimeError("Gradient check failed")
    history = [
        dict(epoch=9, pcc=1.0, wape=0.0),
        dict(epoch=10, pcc=0.02, wape=0.37),
        dict(epoch=11, pcc=0.08, wape=0.41),
    ]
    chosen, tier = select_checkpoint(history, 0.38, 0.075)
    if chosen["epoch"] != 10 or tier != 1:
        raise RuntimeError("Validation selection check failed")
    return dict(synthetic=True, params=5267055, core=20, checks=result)
