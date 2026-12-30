# CytoGraphST

**CytoGraphST links cell-level expression prediction to normalized regional gene totals in H&E images**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)

<p align="center">
  <img src="assets/Figure_1.png" alt="CytoGraphST Architecture and Regional Bias Overview" width="94%"/>
</p>

## Overview

**CytoGraphST** (`5.27M` trainable downstream parameters on cached `owkin/phikon-v2` embeddings) links a count working likelihood, cellular log expression and normalized regional gene totals through a shared expectation at unit exposure.

- **Tri-Scale Gated Visual–Morphology Fusion (`TS-GMF`)** combines concentric `32`, `112` and `448 μm` Phikon-v2 views with nuclear area, H&E optical density and local spatial density. The [fusion module](src/cytographst/models/fusion.py) accepts `16` descriptor channels (nine active descriptors and seven optional zero-padded polygon-shape slots in lung cohorts).
- **Distance-Aware Cell-Graph Transformer (`DA-CGT`)** uses three `8`-head graph attention layers (`d = 256`, per-head QK-LayerNorm) over `60 μm` `12-NN ∪ Delaunay` cell graphs with `20`-dimensional directed edge attributes and learnable log-distance penalties (`src/cytographst/models/graph_transformer.py`).
- **Hybrid Gene-Coexpression Decoder (`Hybrid Gene-GCN`)** pairs a direct linear readout with a two-layer, SVD-initialized graph convolutional network on the training fold’s gene coexpression graph. The default forward pass evaluates both rate branches. [`fold_affine()`](src/cytographst/models/gene_decoder.py) combines them into one affine map, leaving `4,910,722` model parameters as in DirectGeneDual. Of these, `4,905,621` contribute to inference and `5,101` dispersion parameters enter only the count likelihood.
- **Dual-Space ZINB Objective (`DualSpaceCytoGraphST`)** incorporates measured library exposure in the count working likelihood during training and evaluates $P_{ig} = (1 - \pi_{ig})\mu_{ig}$ at unit exposure to predict cellular $\log(1 + P_{ig})$ and regional gene totals (`src/cytographst/models/dual_space_zinb.py`).

## Repository Structure

- `src/cytographst/` contains the model modules (`fusion.py`, `graph_transformer.py`, `gene_decoder.py`, `cytographst.py`, `dual_space_zinb.py`), graph/morphology builders (`data/`) and the four-fold LUAD runner (`luad_runner.py`).
- `scripts/` provides feature extraction (`extract_features.py`), `320 μm` core + `60 μm` margin cache tiling (`prepare_luad_cache.py`) and LUAD training/evaluation CLI (`train_luad.py`).
- `manifests/` contains patient fold definitions and panel masks (`folds/`) together with the evaluation manifest (`MODEL_EVALUATION_MANIFEST.json`).
- `source_data/` contains all `50` summary and granular per-run, per-gene and timing result files supporting `Tables 1–7`, `Figures 1–6`, `Tables S1A–S7E` and `Figure S1` (see [`source_data/README.md`](source_data/README.md)).
- `tests/` contains unit tests for parameter count, algebraic folding, graph construction, fold disjointness and training/evaluation (`test_cytographst.py`).

## Installation & Quick Start

```bash
pip install -e ".[test]"
pytest -q
python scripts/train_luad.py smoke --device cpu
```

### LUAD study fields

Use slide HDF5 files with cell coordinates registered to the study H&E frame in micrometres. The manifest records the upper-left corner of each 320 μm square core and its pre-QC coverage flag. Each core has a 60 μm context margin. The cache retains cells with finite coordinates, finite nuclear area of at least 10 μm² and at least five panel counts by default. The cache reports any ROI whose post-QC count differs from the study in `reference_count_mismatches`.

`--fold-manifest` selects 60 training fields per training donor and 18 evaluation fields per test or validation donor. For example, `P11_fold.json` supplies the P11 test grid and the P19 and P24 training grids. The script reads the P17 validation grid from `P17_fold.json` in the same directory. The HDF5 `patient_id` identifies the donor by default. Use `--donor` to specify it and `--field-set training` or `--field-set evaluation` to check its role. Without a manifest the script tiles a regular grid.

```bash
# P11 test, P17 validation, P19 and P24 training
for donor in P11 P17 P19 P24; do
  python scripts/extract_features.py --slide-dir data/raw/$donor --slide-id $donor --patient-id $donor --phikon-revision 2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd --out-h5 data/h5/$donor.h5
  python scripts/prepare_luad_cache.py --h5 data/h5/$donor.h5 --fold-manifest manifests/folds/P11_fold.json --out-dir cache/P11_fold/$donor
done

# Train and evaluate held-out fold P11
python scripts/train_luad.py train --data cache/P11_fold --test P11 --seed 42 --device cuda --run runs/P11_s42
python scripts/train_luad.py evaluate --data cache/P11_fold --test P11 --seed 42 --device cuda --run runs/P11_s42 --output runs/P11_s42/test_metrics.json
```

## Public Data Accessions

- **LUAD (`P11, P17, P19, P24`)** uses MeowCat example 04, Zenodo [`10.5281/zenodo.20337288`](https://doi.org/10.5281/zenodo.20337288).
- **External CHUV LUAD (`L1, L3, L7`)** is available from NCBI GEO [`GSE311609`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609) (`GSM9509134`, `GSM9509135`, `GSM9509138`).
- **HER2ST (`36` sections, `8` patients)** is available from Zenodo [`10.5281/zenodo.4751624`](https://doi.org/10.5281/zenodo.4751624).
- **Phikon-v2** embeddings used [`owkin/phikon-v2` weights](https://huggingface.co/owkin/phikon-v2/tree/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd). To select the study weights, pass `revision="2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd"` to `PhikonV2Extractor` or `extract_triscale_phikon_features`. The default `None` uses the repository default revision.
- **StarDist** detections used the [`2D_versatile_he` weights (v0.1)](https://github.com/stardist/stardist-models/releases/tag/v0.1).

## Citation & License

Please cite the accompanying manuscript ([`CITATION.cff`](CITATION.cff)). Released under the [MIT License](LICENSE).
