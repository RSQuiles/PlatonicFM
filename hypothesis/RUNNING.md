# Running the analysis on the cluster

How to run the analysis once data, checkpoints and environments are on the cluster: what each step computes, where results go, which figures you get, and roughly how long each step takes.
For downloading assets and building the environments, see `README.md` ("Offline cluster setup").

## Before the first run

1. **Job settings.** `configs/slurm.yaml` follows this cluster's GPU header: `#!/bin/bash -l`, `--partition=gpu`, `--gres=gpu:rtx4090:1`, `--ntasks-per-node=1`, 3 CPUs, `--mem-per-cpu` (32G per CPU for extraction, 64G for analysis). CPU-only baselines (PCA, HVG, random projection) omit the GPU and partition lines; set `cpu_partition` if they need one. Per-model overrides (`slurm:` in `models.yaml`) take `mem_per_cpu`, or `mem` for a total. RTX 4090s have 24 GB, so if a large model (Geneformer V2-316M, UCE-33l, TranscriptFormer) runs out of GPU memory, lower its `batch_size` in `models.yaml`.
2. **CUDA module.** If your GPU nodes need one, add a line such as `module load cuda/...` under `extra_lines`.
3. **Models to run.** `scripts/run.conf` lists the models whose files are already present. Once scFoundation and UCE are downloaded and copied over, uncomment `scfoundation-100m`, `uce-4l` and `uce-33l` there. Once the Replogle probe is built, uncomment `replogle_k562_5k`.

## Commands

### With the scripts (recommended)

All three scripts read the models and datasets from **`scripts/run.conf`**: comment a line out to drop a model or dataset. The same file sets the extraction grouping (`EXTRACT_GROUP`), the analysis env and `CONDA_SETUP` (e.g. `"module load miniforge3"`). To use another selection, run e.g. `RUN_CONF=my.conf bash scripts/01_extract.sh`.

Run the scripts on the login node, from anywhere:

```bash
bash scripts/00_check.sh                 # 0. files, repos, probes, envs + calibration sanity check (--no-sanity to skip)
bash scripts/01_extract.sh               # 1. submit extraction (skips pairs already extracted)
bash scripts/02_analysis.sh              # 2. one analysis job per dataset; refuses while embeddings are missing
bash scripts/03_umap.sh                  #    optional sanity check: UMAP of every model's embedding (CPU job)
```

| Script | Options |
|---|---|
| `00_check.sh` | `--no-sanity` |
| `01_extract.sh` | `--group pair\|model\|all`, `--local` (run here in sequence), `--dry-run`, `--overwrite`, `--time HH:MM:SS`, `--skip-check` |
| `02_analysis.sh` | `--group dataset\|all`, `--time HH:MM:SS`, `--dry-run`, `--force` (analyse whatever is extracted so far), `--local` (run here in sequence, e.g. in an interactive GPU session), `--local --quick` (K=99, no layer grid) |
| `03_umap.sh` | `--models a,b` and `--datasets x,y` (override `run.conf`), `--local`, `--dry-run`, `--layer N`, `--color a,b` (with `--local`), `--overwrite` (with `--local`) |

### Test run in an interactive GPU session

Before submitting many jobs, run the same scripts inside one interactive allocation and watch each model:

```bash
srun --partition=gpu --gres=gpu:rtx4090:1 --cpus-per-task=3 --mem-per-cpu=32G --time=02:00:00 --pty bash -l
cd /cluster/work/boeva/rquiles/PlatonicFM/hypothesis
bash scripts/00_check.sh --no-sanity
bash scripts/01_extract.sh --local                    # every model x dataset in sequence, in this shell
bash scripts/02_analysis.sh --local --quick --force   # quick analysis of whatever has been extracted
```

- **Order.** `--local` always runs as one sequential job (`--group all`, job name `pfm_extract_local`), in the order of `MODELS` in `scripts/run.conf`. Put the models you want to try first at the top.
- **Stopping early.** Press Ctrl-C once you're satisfied. Finished model × dataset pairs are kept: an embedding counts as done only after its `meta.json` is written, so an interrupted pair is redone. The real submission (`bash scripts/01_extract.sh`) then skips everything already extracted; add `--overwrite` to redo it.
- **Logs.** Same as for jobs: banners and the summary go to the terminal, and the per-step logs to `slurm/logs/steps/pfm_extract_local_<id>/`.

### Extraction grouping (`--group`)

| Group | Jobs | Job name | When to use |
|---|---|---|---|
| `pair` (default) | one per model × dataset | `pfm_<model>__<dataset>` | Most parallel; fastest when GPUs are free |
| `model` | one per model, datasets in sequence | `pfm_<model>` | Fewer jobs; each model loads once per dataset in the same allocation |
| `all` | one job, all models × datasets in sequence | `pfm_extract_all` | Queue limits, or a single long GPU allocation |

**Time limits for grouped jobs.** A grouped job requests the sum of its steps' time limits, capped at `max_time` in `configs/slurm.yaml` (24 h by default; set it to your partition's maximum). It also requests the largest CPU, memory and GPU request of any model it runs. `--time` overrides the limit for every job.

**Logging is the same in every mode:**
- **Job log** (`slurm/logs/<job>_<jobid>.out`). Each model × dataset step writes a `START [i/N] model / dataset env=...` banner and an `END ... OK|FAILED(rc=..) <duration>` line. The log ends with a summary table of all steps.
- **Per-step log** (`slurm/logs/steps/<job>_<jobid>/<model>__<dataset>.log`). Holds the full output of each step, even when many steps share one job.
- **Failures.** A failed step, or a conda env that cannot be activated, does not stop the remaining steps. The job exits non-zero if any step failed.
- **Re-submitting** with the same command only redoes the missing pairs.

Progress at any time: `platonic-align status --models ... --datasets ...`, which prints a model × dataset table (`ok <layers>L <cells>c` or `MISSING`).

### Analysis grouping (`02_analysis.sh --group`)

| Group | Jobs | Job name |
|---|---|---|
| `dataset` (default, `ANALYSIS_GROUP` in `run.conf`) | one per dataset, in parallel | `pfm_analysis__<dataset>` |
| `all` | one job, datasets in sequence | `pfm_analysis_all` |

- **Steps per dataset.** In both modes each dataset runs `evaluate → align → extras → plot` as one wrapped step, with the same banners, per-step log (`slurm/logs/steps/<job>_<jobid>/analysis__<dataset>.log`) and summary as extraction.
- **Failures.** A failing sub-step stops that dataset only; the next dataset still runs, and the job exits non-zero.
- **Time limit for `all`.** The `analysis:` time limit (10 h) times the number of datasets, capped at `max_time`; `--time` overrides it.

### The underlying commands

Run these from `hypothesis/` with `conda activate platonic_align`:

```bash
M=geneformer-v1-10m,geneformer-v2-104m,geneformer-v2-316m,scgpt-human,tf-sapiens,tf-exemplar,tf-metazoa,geneformer-v2-104m-random,scgpt-human-random,pca50,hvg2000,random-proj512,scvi
D=census_human_5k,census_mouse_5k

platonic-align check --models $M --datasets $D --only-missing
platonic-align sanity
platonic-align slurm extract --models $M --datasets $D --group pair --dry-run   # inspect slurm/jobs/*.sbatch
platonic-align slurm extract --models $M --datasets $D --group pair
platonic-align status --models $M --datasets $D
platonic-align slurm analysis --datasets $D --models $M
```

For a quick result in an interactive GPU session: `platonic-align align --dataset census_human_5k --K 99 --no-grid`.

## How extraction works

Each job does the following:
1. Loads the probe `.h5ad`. Every model gets exactly the same cells.
2. Runs one model's adapter in that model's own env, under `torch.no_grad`, tokenizing the cells the way the model's own pipeline does.
3. Pools every layer into one vector per cell.
4. Saves the result to `embeddings/<dataset>/<model>/`:
   - `layer_XXX.npy` (cells × dims, float16);
   - `cells.txt`;
   - `meta.json`, which records the final layer, the pooling, cells dropped and the runtime in seconds.

**Layers.** All layers are kept from a single forward pass, through hooks or hidden states. TranscriptFormer is the exception.

| Model | Layers stored | Cell vector | Layers used in the grid |
|---|---|---|---|
| Geneformer V1-10M / V2-104M / V2-316M | 0 (embeddings) + 6 / 12 / 18 | mean over gene tokens | all / all / every 2nd |
| scGPT-human (+ random-init) | 0 + 12 | CLS token (scGPT's own cell embedding) | all |
| scFoundation | 0 + encoder blocks | T token + S token + max over genes + mean over genes, concatenated (4×768) | all |
| UCE-4l / UCE-33l | 1–4 / 1–33, plus final output | CLS token | all / every 4th |
| TranscriptFormer (3 models) | **final layer only** | the model's own cell embedding | none |
| PCA50, HVG2000, random projection, scVI | 1 | none (direct output) | none |

- **TranscriptFormer layers.** Its CLI (`transcriptformer inference`) only returns the final-layer cell embedding and has no layer selection, so one layer is stored. Intermediate layers would need forward hooks through its Python API (not implemented).
- **Disk.** One layer for 5,000 cells at 1,024 dims takes about 10 MB, so each model needs about 0.1–0.4 GB.

## Analysis steps and saved results

All results go to `results/<dataset>/`.

| Step | What it computes | Saved as |
|---|---|---|
| `evaluate` | kNN and logistic-regression classification of the cell-type label from each model's final layer | `performance.parquet`: `model, layer, knn_acc, knn_macro_f1, linear_acc, linear_macro_f1, is_final` |
| `align` | **Final-layer alignment:** every model pair × 11 metrics (mKNN k=10/50, cycle-kNN, CKNNA, CKA linear/RBF/unbiased, RSA, SVCCA, PWCCA, Procrustes). Each score is calibrated against K=500 shuffles of the cell order (Gröger et al.).<br>**Layer grid:** every layer pair × mKNN, CKNNA and linear CKA. The best score over the grid is calibrated against the same shuffles. | `alignment.parquet`: one row per pair × metric × mode<br>`grids/<metric>/<A>__<B>.npz`: full layer × layer matrices, raw and calibrated<br>`analysis_config.json`: the exact settings used |
| `extras` | TwoNN intrinsic dimension of each model, and information imbalance between every ordered pair | `intrinsic_dim.parquet`, `information_imbalance.parquet` |
| `plot` | Figures from the tables above | `figures/*.png` |

**`alignment.parquet` columns:**
- **Pair and metric:** `model_a`, `model_b`, `family_a`, `family_b`, `metric`, `mode` (`final` or `grid:max`), `n` (number of cells).
- **Scores:** `raw`, `tau` (the null critical value), `calibrated` (0 means no better than chance, 1 means the metric's maximum), `p_value`, `p_holm`, `p_bh` (both corrected within each metric × mode).
- **Null summary:** `null_mean`, `null_std`.
- **Layers:** `layer_a`, `layer_b` (for grid rows, the best layer pair).

Tables are saved as CSV instead of parquet if `pyarrow` is missing.

## Figures (`results/<dataset>/figures/`)

**One per metric × mode** (about 14 combinations):
- **`heatmap_<metric>_<mode>.png`:** model × model matrices, raw next to calibrated. Shows how much of the raw similarity is chance level.
- **`scale_<metric>_<mode>.png`:** each model's mean calibrated alignment to the other trained models, against parameter count (log scale). Colors are by family; baselines and random-init models are left out of the reference. This is the central question: does alignment grow with model size?
- **`performance_<metric>_<mode>.png`:** the same alignment against kNN macro-F1. Asks whether better models are also more aligned with each other.

**One per mode:**
- **`raw_vs_calibrated_<mode>.png`:** raw vs calibrated score for every pair, one panel per metric. Shows where raw scores mislead.

**Not generated yet:**
- **Layer × layer heatmaps.** The `.npz` matrices are saved and `plotting.layer_grid` exists, but `plot` does not call it.
- **A combined ID vs OOD figure** (each model's alignment on human vs mouse). Figures are per dataset, so for now compare the `scale_*` figures side by side.

## UMAP sanity check (`scripts/03_umap.sh`)

A visual check that each embedding is sensible before trusting the alignment numbers: do cell types form groups, and is anything (source dataset, sequencing depth) dominating?

**How it works** (`src/platonic_align/umap_plots.py`, command `platonic-align umap`):
1. **Embedding.** For each model, load the stored embedding (final layer by default; `--layer N` for another), as-is.
2. **PCA.** If it is wider than 50 dimensions, reduce it with PCA to 50 (`--n-pcs`).
3. **Graph and UMAP.** Build a 15-nearest-neighbour graph (`--n-neighbors`) and run UMAP with a fixed seed (scanpy). Each model gets its own UMAP; the axes are not comparable between models, only the grouping is.
4. **Cache.** Coordinates are cached in `results/<dataset>/umap/coords/`, so re-plotting with other colours is instant. Use `--overwrite` to recompute.
5. **Figures.** Each model gets its own folder, with one figure per colour key: `results/<dataset>/figures/<model>/umap_<key>_<layer>.png`. Colours are assigned from the probe, so a category has the same colour in every model's figures.
   - **Default keys:** the label (`cell_type`), `tissue_general`, the batch key (`dataset_id`) and `n_counts`.
   - **Panel titles** give the layer, the dimension and, once `02_analysis.sh` has run, the model's kNN macro-F1.

**Colours.** At most 8 colours are distinguishable, so for categorical keys the 8 most frequent categories are coloured and all others drawn grey ("other (N categories)").
- With about 50 cells per type, the "most frequent" types are close to arbitrary. Choose them with `--highlight "B cell,T cell,..."` (applies to the first `--color` key), or rely on the `tissue_general` view.
- `n_counts` is shown as log10 on a single-hue scale.

**Reading it:**
- **Good:** cells of a type or tissue group together.
- **Warning:** colour-by-`dataset_id` panels that split cleanly by study mean the embedding mainly encodes batch.
- **Warning:** a gradient in the `n_counts` panel means it encodes sequencing depth.
- **Reference:** the random-init models and `random-proj512` show what "no learned structure" looks like.

**Running it.** Models not yet extracted are skipped, so it can run while extraction continues:

```bash
bash scripts/03_umap.sh                 # CPU SLURM job (slurm.yaml `umap:`), all datasets in run.conf
bash scripts/03_umap.sh --local         # here; about 10-30 s per model for 5,000 cells
bash scripts/03_umap.sh --local --models scgpt-human,geneformer-v2-104m --datasets census_human_5k   # only these
platonic-align umap --dataset census_human_5k --color cell_type --highlight "B cell,classical monocyte,astrocyte"
```

## Expected running times

These are estimates for 5,000-cell probes on one RTX 4090 (about A100-class speed for inference), based on model size, token length and metric cost; they are not measured. Real numbers end up in each `meta.json` (`seconds`) and in the job logs.

**Checks:** `check` takes seconds; `sanity` about 1–3 min on CPU.

**Extraction.** Jobs run in parallel. Each also spends 1–2 min loading the env and the model.

| Model | Time per probe |
|---|---|
| PCA50 / HVG2000 / random projection (CPU) | < 1 min |
| scVI (trained on the probe) | 5–10 min |
| Geneformer V1-10M | 2–5 min (including tokenization) |
| Geneformer V2-104M (4,096 tokens) | 5–15 min |
| Geneformer V2-316M | 15–30 min |
| scGPT-human | 3–8 min |
| scFoundation | 10–20 min |
| UCE-4l / UCE-33l | 3–8 / 15–40 min |
| tf-sapiens / tf-exemplar / tf-metazoa (final layer) | 10–30 min each; the larger checkpoints take longer |

Total wall-clock time for both probes is about 0.5–1 h: the slowest job plus queue wait. The default 4 h job limit (8 h for UCE-33l) leaves a large margin.

**Analysis job.** One per dataset, and the two datasets run in parallel. The work counts below assume 13 models.

| Step | Work | Time |
|---|---|---|
| `evaluate` | kNN and logistic regression on each final layer | 2–5 min |
| `align`, final layer | 78 pairs × 11 metrics × 501 scores (observed + 500 shuffles). Each model is prepared once per metric, and each shuffle only reindexes it. kNN metrics and CKA are fast; SVCCA, PWCCA and Procrustes redo a small decomposition per shuffle and dominate. | 15–60 min |
| `align`, layer grid | 78 pairs × 3 metrics × (layers A × layers B) × 500 shuffles, about 10⁴ calibrations | 30–90 min |
| `extras` | TwoNN, plus information imbalance for 156 ordered pairs | 5–10 min |
| `plot` | about 45 PNGs | < 1 min |

That comes to about 1–2.5 h per dataset, within the 10 h analysis limit. With all 16 models (adding scFoundation and both UCE), there are 120 pairs instead of 78, so the analysis takes about 1.5× as long.

**End to end:** about 2–4 h from submitting extraction to having figures for both probes, not counting queue wait.
