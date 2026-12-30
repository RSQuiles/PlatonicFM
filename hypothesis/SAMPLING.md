# How the cell samples (probe datasets) are obtained

Every model embeds exactly the same cells: the **probe dataset**. Alignment is only defined between embeddings of the same cells, so probes are built once, ahead of extraction, and stored as `data/probes/<dataset>.h5ad`.

- Command: `platonic-align prepare-data --dataset <name>`.
- Code: `src/platonic_align/data/prepare.py`, with the ortholog mapping in `src/platonic_align/data/orthologs.py`.
- Configuration: `configs/datasets.yaml`.

## 1. The probes

| Probe | Source | Role | Cells × genes | Labels |
|---|---|---|---|---|
| `census_human_5k` | CELLxGENE Census, human, release 2025-11-08 | In-distribution: CELLxGENE human is most models' pretraining corpus | 5,000 × 61,497 | 99 cell types (~50 cells each); 84 source datasets; 28 tissues |
| `census_mouse_5k` | CELLxGENE Census, mouse, same release | Out-of-distribution by species for the human-only models; in-distribution for UCE and tf-exemplar/-metazoa (trained on mouse too) | 5,000 × 53,384 | 100 cell types (50 each); 30 source datasets; 19 tissues |
| `replogle_k562_5k` | Replogle et al. 2022, K562 essential-gene Perturb-seq (scPerturb release, Zenodo 7041849) | Out-of-distribution by state: CRISPR perturbations in one cancer cell line | 5,000 (planned) | top 50 perturbations, including control. **Not built yet** (file not downloaded) |
| `tabula_sapiens_5k` | Local Tabula Sapiens h5ad | Optional alternative in-distribution set | — | Not used |
| `synthetic_1k` | Simulated counts | Tests only; its gene IDs are fake, so real models can't use it | 1,000 × 2,000 | 8 simulated types |

Both Census probes use the same filter:
```
is_primary_data == True  and  disease == 'normal'  and  assay == "10x 3' v3"
```
That keeps each cell once, even when a cell appears in several collections, and only healthy tissue from a single sequencing technology. The assay and the disease state therefore can't confound the comparison between models.

## 2. Building a Census probe, step by step

1. **Filter the cell metadata.** Read the metadata of every cell that passes the filter: `soma_joinid`, `cell_type`, `dataset_id`, `tissue_general`, `assay`. This needs no expression data and is cheap.
2. **Restrict to a block pool** (`pool_blocks: 250`, `block_size: 4096`).
   - Census stores expression in compressed tiles of consecutive cells. Reading one isolated cell downloads a whole tile, measured at about 29 MB, so 5,000–10,000 scattered cells would need about 150–290 GB of downloads.
   - Instead, cells are grouped into blocks of 4,096 consecutive `soma_joinid`s, and 250 blocks are drawn at random among those containing filtered cells. Only cells inside these blocks are candidates, and a block costs about 40 MB.
   - Result: human, 250 of 11,461 blocks, giving 795,312 candidate cells from 89 datasets. Mouse, 250 of 823 blocks, giving 819,538 candidates from 30 datasets.
   - Blocks are drawn uniformly, so the pool spans many datasets. Large datasets occupy more blocks, though, and are more likely to be picked; see the limitations below.
3. **Draw a balanced sample by cell type** of 2 × `n_cells` (10,000) from the pool. The extra cells absorb losses in the quality filter (step 6).
   - Only classes with at least `min_class_size` (50) cells in the pool are eligible, and only the `max_classes` (100) most frequent of those are kept.
   - Every kept class gets an equal share, capped by its size, and what a small class can't use is shared among the others.
4. **Download the raw counts** for exactly those cells (`X_name="raw"`, integer UMI counts).
5. **Standardise genes and cell IDs.**
   - Genes are indexed by Ensembl ID with the version suffix removed (`ENSG…`), keeping a `gene_symbol` column; duplicate IDs are dropped.
   - Cells get stable IDs `census_<soma_joinid>`, so any cell can be traced back to the Census.
   - All genes are kept (61,497 human, 53,384 mouse). Gene selection is left to each model.
6. **Check counts and quality.**
   - The counts must be non-negative integers; otherwise building stops.
   - Cells with fewer than 200 detected genes (`min_genes`) are removed.
7. **Draw the final balanced sample** of `n_cells` = 5,000 by the same per-cell-type rule. With 100 eligible classes, that's 50 cells per type (99 classes in the human probe).
8. **Write the probe.**
   - `X`: raw counts, sparse.
   - `obs`: `cell_type`, `dataset_id`, `tissue_general`, `assay` and `n_counts` (total UMIs).
   - `uns["platonic_align"]`: dataset name, species, regime (`id` or `ood`), label key and batch key.

All randomness uses `seed: 0` (block choice, class sampling), and the Census release is pinned, so rebuilding gives the same cells.

## 3. Building an h5ad probe (Replogle; also Tabula Sapiens)

1. **Read the local file** (`data/raw/<path>`). The URL in the config is a fallback only; Zenodo blocks scripted downloads, so the file has to be downloaded in a browser.
2. **Apply any `obs_filter`,** then a cheap uniform pre-subsample of `presample` cells (300,000 for Replogle) before the counts are loaded into memory.
3. **Take the counts** from `X`, a named layer, or `.raw` (`counts_layer`).
4. **Continue as for Census from step 5:** standardise genes (`gene_id_col` names the Ensembl column), check counts, remove low-quality cells, and draw a balanced sample.
   - For Replogle the sample is balanced by `perturbation`, over the 50 most frequent perturbations (including the non-targeting control) with at least 50 cells each: about 100 cells per perturbation.
   - There is no batch key, since it's one cell line from one screen.

## 4. What each model then does with the probe

Each model's adapter applies its own preprocessing to the raw counts at extraction time, for example Geneformer's rank-value tokenisation or scGPT's binning. The probe stays model-neutral.

**Mouse cells for human-only models** (Geneformer, scGPT, scFoundation, tf-sapiens):
- The probe is mapped to human genes through one-to-one orthologs only (`data/raw/orthologs_mouse_human.tsv`, 17,146 pairs from Ensembl BioMart).
- Mouse genes without a one-to-one human ortholog are dropped.
- Models that handle mouse natively (UCE, tf-exemplar, tf-metazoa) get the mouse genes as they are.

**Dropped cells:**
- A model may drop cells it can't process, for example cells with no genes in its vocabulary. Each extraction records the number dropped in `meta.json` (`n_dropped`).
- The analysis then uses only the cells embedded by all compared models (`cell_set: global` in `analysis.yaml`), so every pair is compared on identical rows.

## 5. Why this design

- **Same cells for every model.** This is required by the calibration, which shuffles the cell correspondence between two embeddings.
- **Balanced by cell type.** No single abundant type, such as T cells or neurons, dominates neighbourhoods and similarity scores; rare and common types weigh equally. The label-prediction metrics (macro-F1) also become meaningful.
- **Many source datasets.** Alignment can't be explained by one study's batch structure. The largest dataset holds 12.5% of the human probe.
- **Raw counts and all genes.** Every model gets the input format it was trained on, with no shared preprocessing that could favour one model.
- **5,000 cells.** Large enough for stable k-NN and kernel statistics; small enough that every extraction takes minutes and the 500-shuffle calibration stays tractable.

## 6. Limitations

1. **Tissue skew from block sampling.** Balance is by cell type, not by tissue or study.
   - Brain is 24% of the human probe and 36% of the mouse probe.
   - The top five mouse datasets hold 44% of its cells.
2. **Which types are covered.** The 100 most frequent types *in the block pool* are kept, so very rare types are absent.
3. **Coarse structure.** With ~100 types across many tissues, much of the alignment may come from separating major lineages. No probe holds the lineage fixed, such as immune cells only.
4. **One assay, healthy tissue only** (human and mouse). This removes confounds, but doesn't test robustness to technology changes or disease.
5. **One sample per probe** (`seed: 0`). Sampling variability is not quantified; a second seed would show it.
6. **Possible overlap with pretraining data.** The human Census probe likely contains cells some models saw during pretraining. That's intended for the in-distribution label, but it is not held-out data.

## 7. Configuration keys (`configs/datasets.yaml`)

| Key | Meaning |
|---|---|
| `source` | `census`, `h5ad` or `synthetic` |
| `organism`, `census_version`, `obs_value_filter` | Census organism, pinned release, metadata filter |
| `pool_blocks`, `block_size` | Block-pool size for Census reads; `pool_blocks: null` disables it (exact sampling, very slow) |
| `path`, `url`, `counts_layer`, `presample`, `obs_filter`, `gene_id_col`, `gene_symbol_col` | h5ad source options |
| `stratify_by`, `n_cells`, `min_class_size`, `max_classes` | Balanced sampling |
| `min_genes` | Minimum detected genes per cell (default 200) |
| `label_key`, `batch_key` | Columns used for evaluation and the UMAP colours |
| `species`, `regime` | `human` or `mouse`; `id` or `ood` (shown in results) |
| `seed` | Random seed (default 0) |

To rebuild a probe, run `platonic-align prepare-data --dataset <name> --overwrite`. Census probes need internet and the `census` extra, so build them on the PC (WSL) and copy them to the cluster.
