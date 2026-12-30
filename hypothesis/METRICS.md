# Analysis metrics: what is computed, how it is calibrated, how it is shown

This document covers the analysis phase (`scripts/02_analysis.sh`, or `platonic-align evaluate | align | extras | plot`). For how to run it, see `RUNNING.md`.

Settings are in `configs/analysis.yaml`; the code is in `src/platonic_align/`:
- `metrics/`: the similarity metrics;
- `calibration.py`: the null calibration;
- `analysis/pairwise.py`: all-pairs alignment;
- `evaluation/`, `extras.py`, `plotting.py`: performance, extra measures, figures.

## 1. Similarity metrics (`align`)

Every metric compares two models' embeddings of the same cells. Cells are matched by ID first, and only cells embedded by all models are used (`cell_set: global`). The metrics fall into three families, following Gröger et al. (2026):

| Family | Metric (setting) | What it measures |
|---|---|---|
| **Neighbourhood** (local structure) | `mknn` (k=10, k=50) | Average overlap of each cell's k nearest neighbours in model A and in model B (Huh et al. 2024) |
| | `cycle_knn` (k=10) | Fraction of cells that get back to themselves by stepping to a neighbour in B, then to a neighbour of that cell in A. **Direction-dependent**, so computed both ways (A→B and B→A) |
| | `cknna` (k=10) | CKA computed only over edges that are neighbours in both models |
| **Spectral** (global, linear) | `cka_linear` | Linear CKA |
| | `cka_rbf` (σ = median distance) | Kernel CKA with a Gaussian kernel |
| | `cka_unbiased` | Linear CKA with an estimator that corrects its small-sample upward bias (Song et al. 2012) |
| | `svcca` (99% variance, ≤200 dims) | Mean canonical correlation between the top-variance subspaces (Raghu et al. 2017) |
| | `pwcca` (same) | Projection-weighted CCA. Direction-dependent, so computed both ways |
| **Geometric** | `rsa` | Spearman correlation between the two cell × cell distance matrices |
| | `procrustes` | 1 − orthogonal Procrustes distance, after centring and scaling to unit norm (Williams et al. 2021) |

Neighbourhood metrics use cosine distance. Embeddings of different widths are handled by each metric itself; nothing is padded or truncated before comparison.

### Two comparison modes

- **`final`:** each model's final layer, with all 11 metrics. This is the main result.
- **`grid:max`:** every layer of A against every layer of B, for mKNN (k=10), CKNNA and linear CKA.
  - The reported score is the **best layer pair**, and that pair is recorded (`layer_a`, `layer_b`).
  - Some models compare only a subset of layers to save time: Geneformer V2-316M every 2nd layer, UCE-33l every 4th (`analysis_layers` in `models.yaml`).
  - TranscriptFormer and the baselines have one layer each.

## 2. Calibration (Gröger et al. 2026)

A raw similarity score can't be read on its own: its chance level depends on the number of cells, the embedding widths and the metric. Every score is therefore compared against a null built from the same two embeddings with the cell correspondence destroyed.

1. **Shuffled scores.** B's cell order is shuffled K = 500 times, and the score is recomputed each time. That shows what the score looks like when the two models aren't matched cell to cell.
2. **Chance threshold τ.** The 95th percentile (α = 0.05) of the observed score together with the 500 shuffled ones. Formally, the ⌈(1−α)(K+1)⌉-th smallest value.
3. **Calibrated score.** `(raw − τ) / (max − τ)`, clipped to [0, 1]. 0 means no better than chance; 1 means the metric's maximum.
4. **p-value.** `(1 + number of shuffled scores ≥ observed) / (K + 1)`. It is then corrected across all model pairs within each metric × mode, both with Holm (`p_holm`) and with Benjamini–Hochberg (`p_bh`).
5. **Layer grid.** Each shuffle is applied to all of B's layers at once, and the null is built from the best-over-the-grid score of each shuffle. Without this, models with many layers would look more aligned simply because more layer pairs were tried (the depth confound).
6. **Shared shuffles.** The same 500 shuffles are used for every pair and every layer (`seed: 0`), so scores are directly comparable.

For speed, each embedding is prepared once per metric (neighbour graph, centred kernel matrix or subspace basis), and each shuffle only reindexes that preparation. On the same shuffles, the results match the reference implementation `calibrated_similarity`, as checked in `tests/test_calibration.py`.

**Sanity check.** `platonic-align sanity` (step 0) repeats these tests on random data. Raw scores drift with width and depth, while calibrated scores should stay near 0. The results are in `results/sanity/sanity.csv`.

## 3. Other measures

- **`evaluate`: label prediction.** How well each final layer predicts the cell-type label, using 5-fold stratified cross-validation:
  - kNN classifier, k=15, cosine distance;
  - logistic regression on standardised features.

  Output columns: `knn_acc`, `knn_macro_f1`, `linear_acc`, `linear_macro_f1`. `--all-layers` evaluates every layer.
- **`extras`:**
  - **TwoNN intrinsic dimension** of each final layer (Facco et al. 2017).
  - **Information imbalance** Δ(A→B) for every ordered pair (Glielmo et al. 2022). About 0 means A's neighbourhoods predict B's; about 1 means A carries no information about B.

## 4. Saved results (`results/<dataset>/`)

| File | Contents |
|---|---|
| `alignment.parquet` | One row per pair × metric × mode (columns below) |
| `grids/<metric>/<A>__<B>.npz` | Full layer × layer matrices, raw (`S`) and calibrated (`S_calibrated`), with the layer indices |
| `performance.parquet` | Label-prediction scores per model (and per layer with `--all-layers`) |
| `intrinsic_dim.parquet` | `model, dim, twonn_id` |
| `information_imbalance.parquet` | `from, to, delta` |
| `analysis_config.json` | Exact settings used for the run |

Tables are written as CSV instead if `pyarrow` is missing.

**`alignment.parquet` columns:**
- **pair:** `dataset`, `model_a`, `model_b`, `family_a`, `family_b`;
- **metric:** `metric` (with its settings, e.g. `mknn[k=10,distance=cosine]`), `metric_name`, `metric_family`, `mode` (`final` or `grid:max`), `n` (cells);
- **score:** `raw`, `tau`, `calibrated`, `p_value`, `p_holm`, `p_bh`;
- **null:** `K`, `alpha`, `null_mean`, `null_std`;
- **layers:** `layer_a`, `layer_b`, plus `n_layers_a` and `n_layers_b` for grid rows.

## 5. Figures (`results/<dataset>/figures/`)

**For each metric × mode** (about 14 combinations):
- **`heatmap_<metric>_<mode>.png`:** model × model matrices, raw next to calibrated. Shows how much of the raw similarity is just chance.
- **`scale_<metric>_<mode>.png`:** each model's mean calibrated alignment to the other trained models, against parameter count (log scale), coloured by family. Baseline and random-init models are left out of the reference (`exclude_from_reference_families`). This is the main question: does alignment grow with scale?
- **`performance_<metric>_<mode>.png`:** the same alignment against kNN macro-F1. Do better models converge?

**Once per mode:**
- **`raw_vs_calibrated_<mode>.png`:** raw vs calibrated score for every pair, one panel per metric. Shows where raw numbers mislead.

**Not plotted yet:**
- the layer × layer grids (saved as `.npz`; `plotting.layer_grid` exists but `plot` does not call it);
- a combined human-vs-mouse comparison;
- the intrinsic dimension and information imbalance tables.

The UMAPs (`figures/<model>/umap_*.png`, from `scripts/03_umap.sh`) are a separate visual sanity check, not part of the calibrated analysis.

## References

- Huh, Cheung, Wang & Isola (2024). The Platonic Representation Hypothesis. arXiv:2405.07987.
- Gröger, Wen & Brbić (2026). arXiv:2602.14486 (ICML 2026): permutation null-calibration of representational similarity.
- Facco et al. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information. *Sci. Rep.*
- Glielmo et al. (2022). Ranking the information content of distance measures. *PNAS Nexus*.
- Raghu et al. (2017). SVCCA. *NeurIPS*.
- Song et al. (2012). Feature selection via dependence maximization. *JMLR*.
- Williams et al. (2021). Generalized shape metrics on neural representations. *NeurIPS*.
