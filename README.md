# CytoGraphST

**CytoGraphST links cell-level expression prediction to normalized regional gene totals in H&E images**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)

<p align="center">
  <img src="assets/Figure_1.png" alt="CytoGraphST Architecture and Regional Bias Overview" width="94%"/>
</p>

## Overview

**CytoGraphST** (`5.27M` trainable downstream parameters on precomputed `owkin/phikon-v2` embeddings) links a count working likelihood, cellular log expression and normalized regional gene totals through a shared expectation at unit exposure:

- **Tri-Scale Gated Visual–Morphology Fusion (`TS-GMF`)**: combines concentric `32`, `112` and `448 μm` `Phikon-v2` views with `16` nuclear geometry, H&E optical density and local spatial density descriptors (`src/cytographst/models/fusion.py`).
- **Distance-Aware Cell-Graph Transformer (`DA-CGT`)**: three `8`-head graph attention layers (`d = 256`, per-head QK-LayerNorm) over `60 μm` `12-NN ∪ Delaunay` cell graphs with `20`-dimensional directed edge attributes and learnable log-distance penalties (`src/cytographst/models/graph_transformer.py`).
- **Hybrid Gene-Coexpression Decoder (`Hybrid Gene-GCN`)**: pairs a direct linear readout with a two-layer SVD-initialized training-fold gene-coexpression GCN whose rate branches collapse algebraically to one affine map at inference (`src/cytographst/models/gene_decoder.py`).
- **Dual-Space ZINB Objective (`DualSpaceCytoGraphST`)**: incorporates measured library exposure in the count working likelihood during training and evaluates $P_{ig} = (1 - \pi_{ig})\mu_{ig}$ at unit exposure to predict cellular $\log(1 + P_{ig})$ and regional gene totals (`src/cytographst/models/dual_space_zinb.py`).

## Repository Structure

- `src/cytographst/` — model modules (`fusion.py`, `graph_transformer.py`, `gene_decoder.py`, `cytographst.py`, `dual_space_zinb.py`), graph/morphology builders (`data/`) and the four-fold LUAD runner (`luad_runner.py`).
- `scripts/` — feature extraction (`extract_features.py`), `320 μm` core + `60 μm` margin cache tiling (`prepare_luad_cache.py`) and LUAD training/evaluation CLI (`train_luad.py`).
- `manifests/` — patient fold definitions and panel masks (`folds/`) together with the evaluation manifest (`MODEL_EVALUATION_MANIFEST.json`).
- `source_data/` — all `50` canonical summary and granular per-run, per-gene and timing result files supporting `Tables 1–7`, `Figures 1–6`, `Tables S1A–S7E` and `Figure S1` (see [`source_data/README.md`](source_data/README.md)).
- `tests/` — unit tests for parameter count, algebraic folding, graph construction, fold disjointness and training/evaluation (`test_cytographst.py`).

## Installation & Quick Start

```bash
pip install -e ".[test]"
pytest -q
python scripts/train_luad.py smoke --device cpu
```

To prepare slide caches from public Xenium + H&E inputs and train/evaluate one LUAD fold (for example, held-out test patient `P11`):

```bash
# 1. Extract concentric Phikon-v2 embeddings and raw 16D descriptors per donor
python scripts/extract_features.py --slide-dir data/raw/P11 --slide-id P11 --patient-id P11 --out-h5 data/h5/P11.h5

# 2. Tile slides into 320 um cores + 60 um context margins (60 fields per training donor)
python scripts/prepare_luad_cache.py --h5 data/h5/P19.h5 --patient-id P19 --max-fields 60 --out-dir cache/P19
python scripts/prepare_luad_cache.py --h5 data/h5/P24.h5 --patient-id P24 --max-fields 60 --out-dir cache/P24
python scripts/prepare_luad_cache.py --h5 data/h5/P17.h5 --patient-id P17 --out-dir cache/P17
python scripts/prepare_luad_cache.py --h5 data/h5/P11.h5 --patient-id P11 --out-dir cache/P11

# 3. Train and evaluate held-out fold P11
python scripts/train_luad.py train --data cache --test P11 --seed 42 --device cuda --run runs/P11_s42
python scripts/train_luad.py evaluate --data cache --test P11 --seed 42 --device cuda --run runs/P11_s42 --output runs/P11_s42/test_metrics.json
```

## Public Data Accessions

- **LUAD (`P11, P17, P19, P24`)**: MeowCat example 04, Zenodo [`10.5281/zenodo.20337288`](https://doi.org/10.5281/zenodo.20337288).
- **External CHUV LUAD (`L1, L3, L7`)**: NCBI GEO [`GSE311609`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609) (`GSM9509134`, `GSM9509135`, `GSM9509138`).
- **HER2ST (`36` sections, `8` patients)**: Zenodo [`10.5281/zenodo.4751624`](https://doi.org/10.5281/zenodo.4751624).
- **Pretrained weights**: `owkin/phikon-v2` on [Hugging Face](https://huggingface.co/owkin/phikon-v2); `StarDist` `2D_versatile_he` on [GitHub](https://github.com/stardist/stardist-models/releases/tag/v0.1).

## Citation & License

Please cite the accompanying manuscript ([`CITATION.cff`](CITATION.cff)). Released under the [MIT License](LICENSE).
