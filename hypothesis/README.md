# PlatonicFM: calibrated representational alignment of single-cell foundation models

Do single-cell foundation models (scFMs) converge to a shared representation of cells? This framework applies the analysis of
Huh et al. (2024, *Platonic Representation Hypothesis*) and Edamadaka et al. (2025, *Universally Converging
Representations of Matter*) to scFMs. It uses the **permutation null-calibrated** similarity scores of Gröger, Wen &
Brbić (ICML 2026, *Revisiting the PRH: An Aristotelian View*), which remove the width (d/n) and depth (max over
layer pairs) confounders.

Prior-work check (Dec 2026): no published study measures cross-model representational alignment across scFMs,
calibrated or not. The closest work covers EEG, astronomy, medical imaging and interatomic potentials, single-model
layer studies, and zero-shot benchmarks that never compare embedding spaces with each other.

## Design

```
probe datasets ──► per-model extraction (SLURM, own conda env) ──► embedding store ──► analysis (any machine, GPU optional)
 data/probes/*.h5ad   platonic-align extract --model M --dataset D      embeddings/D/M/      evaluate · align · extras · plot
```

| module | role |
|---|---|
| `metrics/` | mKNN, cycle-kNN, CKNNA, linear/RBF/unbiased CKA, SVCCA, PWCCA, RSA, Procrustes. `prepare()` builds a permutation-invariant state once; `score(sx, sy, perm)` evaluates on the row-permuted Y by *relabelling* (kNN graphs: O(nk²); Gram/RDM: O(n²); CCA: small p×q SVD). |
| `calibration.py` | Algorithm 1 (scalar) and Algorithm 2 (aggregation-aware, same permutation for all layers). Calibrated score `max((s-τ)/(s_max-τ),0)`, τ = ⌈(1-α)(K+1)⌉-th order statistic, add-one p-value. Matches the reference package `calibrated-similarity` exactly on identical permutations (tested). |
| `data/` | probe datasets with raw counts, Ensembl ids and stable cell ids. Sources: CELLxGENE Census, h5ad (path/URL), synthetic. Stratified subsampling; mouse→human one-to-one orthologs for human-only models. |
| `embeddings/adapters/` | one adapter per family; heavy imports are lazy. All hidden layers are stored, pooled to a cell vector. |
| `embeddings/store.py` | `embeddings/{dataset}/{model}/layer_XXX.npy` + `cells.txt` + `meta.json`; analysis intersects cell ids. |
| `analysis/` | all pairs × metrics, `final` (own embedding) and `grid:max` (best layer pair, depth-calibrated); Holm/BH over pairs. |
| `evaluation/` | kNN and linear-probe label prediction (performance axis). |
| `extras.py` | TwoNN intrinsic dimension, information imbalance (Edamadaka et al.). |
| `slurm/` | renders one job per (model, dataset), each activating that model's env. |

### Models (configs/models.yaml)

| family | variants | layers stored | pooling |
|---|---|---|---|
| Geneformer | V1-10M, V2-104M, V2-316M | embeddings + every block | mean over gene tokens (or `cls`, V2) |
| scGPT | whole-human | input + every block | CLS (scGPT's cell embedding) |
| scFoundation | 100M | input + every block + normed encoder output | T, S, max, mean (`pool: all`) |
| UCE | 4-layer, 33-layer | pos-enc + every block (CLS) + UCE embedding | CLS |
| TranscriptFormer | sapiens, exemplar, metazoa | final layer only (the CLI has no layer selection) | model's cell embedding |
| controls | random-init Geneformer-V2-104M and scGPT; PCA-50, HVG-2000, random projection, scVI | — | — |

C2S-Scale, Tahoe-X1 and AIDO.Cell are not included in this version.

### Probe datasets (configs/datasets.yaml)

* `census_human_5k`: in-distribution, CELLxGENE primary human cells, balanced across cell types.
* `census_mouse_5k`: OOD for human-only models. Note that UCE and TF-exemplar/-metazoa were trained on mouse.
* `replogle_k562_5k`: OOD, a Perturb-seq screen labelled by perturbation.
* `tabula_sapiens_5k`: optional, from a local h5ad.
* `synthetic_1k`: tests only.

## Quick start (local, CPU, no model environments)

```bash
uv venv .venv && uv pip install -e ".[analysis,dev]"
pytest                                   # metrics, calibration vs reference package, end-to-end smoke test
platonic-align sanity                        # synthetic H0: raw scores drift with d/n and depth, calibrated stay 0
platonic-align prepare-data --dataset synthetic_1k
for m in pca50 hvg2000 random-proj512; do platonic-align extract --model $m --dataset synthetic_1k --device cpu; done
platonic-align evaluate --dataset synthetic_1k
platonic-align align    --dataset synthetic_1k --device cpu --K 99
platonic-align plot     --dataset synthetic_1k
```

## Offline cluster setup (compute side has pip/conda + GitHub, but no Hugging Face, figshare, Zenodo, Census)

Everything that needs the open internet happens on a workstation; the cluster only builds envs and runs jobs.

**A. On a machine with internet** (Linux/macOS, or WSL on Windows: CELLxGENE Census has no Windows wheels)

```bash
uv venv --python 3.11 ~/venvs/platonic_align && source ~/venvs/platonic_align/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[analysis,census]" huggingface_hub gdown
bash scripts/fetch_assets.sh          # weights -> checkpoints/, Replogle + orthologs -> data/raw/; ends with OK/MISSING
for d in synthetic_1k census_human_5k census_mouse_5k replogle_k562_5k; do platonic-align prepare-data --dataset $d; done
platonic-align check --no-envs        # everything except the conda envs should be OK
```

Manual (browser-only) downloads that `fetch_assets.sh` reports as MISSING:
* **UCE**: figshare blocks scripted downloads. From
  <https://figshare.com/articles/dataset/Universal_Cell_Embedding_Model_Files/24320806> save `species_chrom.csv`,
  `species_offsets.pkl`, `all_tokens.torch`, `4layer_model.torch`, `protein_embeddings.tar.gz` into
  `checkpoints/UCE/model_files/` and `33l_8ep_1024t_1280.torch` into `checkpoints/UCE/`; then re-run
  `bash scripts/fetch_assets.sh uce` (md5 check + unpacking). About 15 GB.
* **scFoundation**: `models.ckpt` from the SharePoint folder in
  [scFoundation/model/README.md](https://github.com/biomap-research/scFoundation/blob/main/model/README.md)
  → `checkpoints/scFoundation/models.ckpt`.
* **Replogle K562** (Zenodo answered scripted downloads with HTTP 403): `ReplogleWeissman2022_K562_essential.h5ad`
  from <https://zenodo.org/records/7041849> → `data/raw/`, then `platonic-align prepare-data --dataset replogle_k562_5k`.
* **scGPT** (only if `gdown` failed): the whole-human folder from the scGPT README → `checkpoints/scGPT_human/`.

Copy to the cluster (code + `data/` + `checkpoints/`, ~30 GB; `rsync` resumes if interrupted):

```bash
rsync -avP --exclude .venv --exclude __pycache__ --exclude work --exclude slurm/jobs \
  ./ <user>@<cluster>:<project-dir>/hypothesis/
```

**B. On the cluster login node**

```bash
cd <project-dir>/hypothesis
CONDA_SETUP="module load miniforge3" bash scripts/setup_cluster_envs.sh    # all envs + import tests + check
```

The script does the following (shown for reference, or to run by hand):

```bash
git clone https://github.com/snap-stanford/UCE ~/repos/UCE
git clone https://github.com/biomap-research/scFoundation ~/repos/scFoundation
for e in platonic_align geneformer scgpt scfoundation uce transcriptformer scvi; do conda env create -f envs/$e.yml; done
conda activate platonic_align   && pip install -e ".[analysis]"
conda activate pfm-geneformer   && pip install -e checkpoints/Geneformer && pip install -e . --no-deps
conda activate pfm-uce          && pip install -r ~/repos/UCE/requirements.txt && pip install -e . --no-deps
for e in pfm-scgpt pfm-scfoundation pfm-transcriptformer pfm-scvi; do conda activate $e && pip install -e . --no-deps; done
```

* The env files pin `torch` from PyPI (CUDA 12 builds). If `nvidia-smi` on a GPU node reports an older driver, reinstall
  torch in that env with `--index-url https://download.pytorch.org/whl/cu118` (scGPT needs `torch==2.1.2`).
* Check `configs/slurm.yaml` (set up for partition `gpu`, `rtx4090` GPUs, `--mem-per-cpu`; add `module load ...` in `extra_lines` if needed). Jobs already export
  `HF_HUB_OFFLINE=1` so nothing tries to reach Hugging Face.

Then:

```bash
conda activate platonic_align
platonic-align check                  # all OK (files, repos, probes, conda envs), else it lists what is missing
platonic-align sanity
platonic-align slurm extract --datasets census_human_5k --dry-run   # inspect slurm/jobs/*.sbatch
platonic-align slurm extract --datasets census_human_5k
```

## Cluster workflow (SLURM)

1. Edit `configs/paths.yaml` (scratch locations), `configs/slurm.yaml` (partition, account, GPU type, conda setup) and
   the `repo` / `checkpoint` entries in `configs/models.yaml`.
2. Create the environments in `envs/` and install this package into each one (see *Offline cluster setup*).
3. Build probes: `platonic-align prepare-data --dataset census_human_5k` (likewise the other probes; on an offline
   cluster do this on the workstation and copy `data/probes/`).
4. Submit extractions: `platonic-align slurm extract --models all --datasets census_human_5k`. Add `--dry-run` to inspect
   `slurm/jobs/*.sbatch` first. Already-extracted pairs are skipped.
5. Check progress with `platonic-align list`, then run the analysis: `platonic-align slurm analysis --datasets census_human_5k`
   (evaluate → align → extras → plot).

Outputs in `results/{dataset}/`:
* `alignment.parquet`: one row per (pair, metric, mode) with columns n, raw, tau, calibrated, p_value, p_holm, p_bh,
  null_mean, null_std, best layers.
* `performance.parquet`.
* `grids/` with layer×layer raw and calibrated grids.
* `intrinsic_dim`, `information_imbalance`.
* `figures/`: heatmaps (raw vs calibrated), raw-vs-calibrated scatter, alignment vs parameters, alignment vs performance.

### Cost

n = 5,000 cells and K = 500. Neighbourhood metrics need tiny states and O(nk²) per draw. Gram and RDM metrics keep an
n×n float32 matrix per model (100 MB), and each draw is O(n²). Layer grids cache all of model B's layer states;
use `analysis_layers: "stride:N"` for deep models (UCE-33L, Geneformer-316M).

## Adding a model

Subclass `Adapter` in `embeddings/adapters/<name>.py`. Decorate it with `@register("<name>")`, add the module to
`_MODULES` in `adapters/base.py`, and implement `extract(adata, dataset) -> ExtractionResult(layers, cell_ids,
final_layer, pooling)`. `LayerCapture` (in `_torch_utils.py`) captures block outputs with forward hooks. Add an entry
to `models.yaml` and an env file.

## Caveats and things to verify before trusting results

* **The model adapters are untested against real checkpoints.** They follow the upstream code (Geneformer
  tokenizer, `scgpt.tasks.embed_data`, scFoundation `get_embedding.py`, UCE `eval_single_anndata.py`, TranscriptFormer
  CLI), checked against their sources in Dec 2026. UCE layer capture verifies its row order against
  `obsm['X_uce']` and refuses to write on mismatch. For the others, compare the stored final layer with each model's
  official embedding on a few cells.
* **Parameter counts** in `models.yaml` marked `approx`/`verify` must be checked before plotting against scale.
  TranscriptFormer variants differ mainly in training species, not size.
* **Dataset sources:** the Replogle URL/columns and the Census filter strings should be checked on first run.
* **cycle-kNN(X, X) < 1** by its definition (Eq. 35). The calibrated score is still valid but cannot reach 1.
* **Procrustes** is computed on centred, unit-Frobenius representations, with zero-padding for unequal widths.
* **PWCCA/SVCCA** run on the SVD-reduced space (99% variance, ≤ 200 dimensions).
