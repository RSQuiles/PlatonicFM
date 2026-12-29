"""Build probe datasets: the identical cells that every model embeds.

Standard probe AnnData (written to ``{paths.probes}/{dataset}.h5ad``):

* ``X``: raw integer counts (CSR, float32); each adapter applies its own preprocessing
* ``var_names``: Ensembl gene ids; ``var['ensembl_id']``, ``var['gene_symbol']``
* ``obs_names``: unique, stable cell ids; ``obs[label_key]``, ``obs[batch_key]``, ``obs['n_counts']``
* ``uns['platonic_align']``: dataset name, species, regime (id|ood), label_key, batch_key

Sources: ``synthetic`` (tests / smoke runs), ``h5ad`` (local path or URL), ``census``
(CELLxGENE Census; needs the ``census`` extra).
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- sampling
def stratified_sample(labels: pd.Series, n: int, seed: int = 0, min_class_size: int = 1,
                      max_classes: Optional[int] = None) -> np.ndarray:
    """Positions of a class-balanced sample of size <= n (water-filling quotas, capped by class size).

    Classes smaller than ``min_class_size`` are dropped; ``max_classes`` keeps the most frequent ones.
    """
    rng = np.random.default_rng(seed)
    counts = labels.value_counts()
    counts = counts[counts >= min_class_size]
    if max_classes is not None:
        counts = counts.iloc[:max_classes]
    if counts.empty:
        raise ValueError("no class satisfies min_class_size")
    sizes = counts.to_numpy()
    quota = np.zeros_like(sizes)
    remaining = min(n, sizes.sum())
    active = np.ones(len(sizes), dtype=bool)
    while remaining > 0 and active.any():
        share = max(remaining // active.sum(), 1)
        for i in np.flatnonzero(active):
            take = min(share, sizes[i] - quota[i], remaining)
            quota[i] += take
            remaining -= take
            if quota[i] >= sizes[i]:
                active[i] = False
            if remaining == 0:
                break
    pos = []
    lab = labels.to_numpy()
    for cls, q in zip(counts.index, quota):
        idx = np.flatnonzero(lab == cls)
        pos.append(rng.choice(idx, size=int(q), replace=False))
    return np.sort(np.concatenate(pos))


# --------------------------------------------------------------------------- sources
def _synthetic(spec: Dict[str, Any]):
    import anndata as ad

    rng = np.random.default_rng(spec.get("seed", 0))
    n = int(spec.get("n_cells", 1000))
    g = int(spec.get("n_genes", 2000))
    c = int(spec.get("n_types", 8))
    b = int(spec.get("n_batches", 2))
    types = rng.integers(0, c, size=n)
    batches = rng.integers(0, b, size=n)
    base = rng.gamma(0.6, 1.0, size=g)
    prog = rng.lognormal(0.0, 1.0, size=(c, g)) * (rng.random((c, g)) < 0.1) + 1.0
    beff = rng.lognormal(0.0, 0.2, size=(b, g))
    depth = rng.lognormal(np.log(2000), 0.4, size=n)
    mu = base[None] * prog[types] * beff[batches]
    mu = mu / mu.sum(1, keepdims=True) * depth[:, None]
    X = rng.negative_binomial(2, 2 / (2 + mu)).astype(np.float32)
    ens = [f"ENSG{i:011d}" for i in range(g)]
    obs = pd.DataFrame({"cell_type": [f"type_{t}" for t in types], "batch": [f"batch_{x}" for x in batches]},
                       index=[f"cell_{i:06d}" for i in range(n)])
    var = pd.DataFrame({"ensembl_id": ens, "gene_symbol": [f"GENE{i}" for i in range(g)]}, index=ens)
    return ad.AnnData(sp.csr_matrix(X), obs=obs, var=var)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        log.info("downloading %s -> %s", url, dest)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def _h5ad(spec: Dict[str, Any], raw_dir: Path):
    import anndata as ad

    path = Path(spec["path"]).expanduser() if spec.get("path") else None
    if path is not None and not path.is_absolute():
        path = raw_dir / path
    if (path is None or not path.exists()) and spec.get("url"):
        path = _download(spec["url"], path or raw_dir / Path(spec["url"]).name)
    if path is None or not path.exists():
        raise FileNotFoundError(f"{spec['name']}: h5ad not found at {path}; set 'path' or 'url' in datasets.yaml")
    adata = ad.read_h5ad(path, backed="r")
    mask = np.ones(adata.n_obs, dtype=bool)
    for col, values in (spec.get("obs_filter") or {}).items():
        mask &= adata.obs[col].isin(values if isinstance(values, list) else [values]).to_numpy()
    obs = adata.obs[mask]
    pos = np.flatnonzero(mask)
    pre = int(spec.get("presample", 0))
    if pre and len(pos) > pre:  # cheap uniform pre-subsample of huge files before loading counts
        pos = np.sort(np.random.default_rng(spec.get("seed", 0)).choice(pos, pre, replace=False))
        obs = adata.obs.iloc[pos]
    sub = adata[pos].to_memory()
    layer = spec.get("counts_layer")
    if layer == "raw":
        X = sub.raw.X
        var = sub.raw.var.copy()
    else:
        X = sub.layers[layer] if layer else sub.X
        var = sub.var.copy()
    out = ad.AnnData(sp.csr_matrix(X, dtype=np.float32), obs=obs.copy(), var=var)
    return out


def _census_block_pool(obs: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    """Restrict the candidate cells to ``pool_blocks`` random runs of ``block_size`` consecutive soma_joinids.

    Census X is stored in compressed tiles of consecutive cells: fetching one isolated cell downloads a
    whole tile (~29 MB measured on the 2025-11-08 human Census), so 10k scattered cells would pull ~290 GB,
    while a run of 4096 consecutive cells costs ~40 MB. Sampling inside a few hundred random blocks keeps
    the read to a few GB; blocks are drawn uniformly over those holding filtered cells, so the pool still
    spans many datasets. ``pool_blocks: null`` disables this (exact sampling, very slow over the network).
    """
    n_blocks = spec.get("pool_blocks", 250)
    if not n_blocks:
        return obs
    bs = int(spec.get("block_size", 4096))
    block = obs["soma_joinid"].to_numpy() // bs
    uniq = np.unique(block)
    rng = np.random.default_rng(spec.get("seed", 0))
    chosen = rng.choice(uniq, size=min(int(n_blocks), len(uniq)), replace=False)
    pool = obs[np.isin(block, chosen)]
    log.info("census block pool: %d of %d blocks (%d cells each), %d candidate cells from %d datasets",
             len(chosen), len(uniq), bs, len(pool), pool["dataset_id"].nunique())
    return pool


def _census(spec: Dict[str, Any]):
    import cellxgene_census

    organism = spec.get("organism", "homo_sapiens")
    with cellxgene_census.open_soma(census_version=spec.get("census_version", "stable")) as census:
        exp = census["census_data"][organism]
        cols = sorted({"soma_joinid", spec.get("stratify_by", "cell_type"), spec.get("label_key", "cell_type"),
                       spec.get("batch_key", "dataset_id"), "dataset_id", "tissue_general", "assay"})
        obs = exp.obs.read(value_filter=spec.get("obs_value_filter"), column_names=cols).concat().to_pandas()
        log.info("census filter matched %d cells", len(obs))
        obs = _census_block_pool(obs, spec)
        pos = stratified_sample(obs[spec.get("stratify_by", "cell_type")], int(spec.get("n_cells", 5000)) * 2,
                                seed=spec.get("seed", 0), min_class_size=int(spec.get("min_class_size", 1)),
                                max_classes=spec.get("max_classes"))
        ids = obs["soma_joinid"].to_numpy()[pos]
        adata = cellxgene_census.get_anndata(census, organism=organism, obs_coords=ids, X_name="raw")
    adata.obs_names = [f"census_{i}" for i in adata.obs["soma_joinid"]]
    adata.var = adata.var.rename(columns={"feature_id": "ensembl_id", "feature_name": "gene_symbol"})
    adata.var_names = adata.var["ensembl_id"].astype(str).to_numpy()
    return adata


# --------------------------------------------------------------------------- standardisation
def _standardise_var(adata, spec):
    var = adata.var
    id_col, sym_col = spec.get("gene_id_col"), spec.get("gene_symbol_col")
    ens = var[id_col] if id_col else (var["ensembl_id"] if "ensembl_id" in var else pd.Series(var.index, index=var.index))
    if sym_col:
        sym = var[sym_col]
    elif "gene_symbol" in var:
        sym = var["gene_symbol"]
    elif "feature_name" in var:
        sym = var["feature_name"]
    else:
        sym = pd.Series(var.index, index=var.index)
    ens = ens.astype(str).str.split(".").str[0]  # drop Ensembl version suffix
    if not ens.str.startswith("ENS").mean() > 0.5:
        raise ValueError(f"{spec['name']}: var ids do not look like Ensembl ids; set gene_id_col")
    keep = ~ens.duplicated().to_numpy()
    adata = adata[:, keep].copy()
    adata.var = pd.DataFrame({"ensembl_id": ens.to_numpy()[keep], "gene_symbol": sym.astype(str).to_numpy()[keep]},
                             index=ens.to_numpy()[keep])
    return adata


def _check_counts(X) -> None:
    data = X.data if sp.issparse(X) else np.asarray(X)
    sample = data[: 100_000]
    if sample.size and (sample.min() < 0 or not np.allclose(sample, np.round(sample))):
        raise ValueError("X does not look like raw counts (negative or non-integer values); set counts_layer")


def build_probe(spec: Dict[str, Any], paths: Dict[str, Path]):
    """Load the source, filter, stratified-subsample, standardise; return the probe AnnData."""
    src = spec.get("source", "h5ad")
    if src == "synthetic":
        adata = _synthetic(spec)
    elif src == "h5ad":
        adata = _h5ad(spec, paths["raw"])
    elif src == "census":
        adata = _census(spec)
    else:
        raise ValueError(f"unknown source {src!r}")

    adata = _standardise_var(adata, spec)
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    _check_counts(adata.X)
    n_genes = np.asarray((adata.X > 0).sum(1)).ravel()
    adata = adata[n_genes >= int(spec.get("min_genes", 200))].copy()

    label_key = spec.get("label_key", "cell_type")
    strat = spec.get("stratify_by", label_key)
    pos = stratified_sample(adata.obs[strat].astype(str), int(spec.get("n_cells", 5000)), seed=spec.get("seed", 0),
                            min_class_size=int(spec.get("min_class_size", 1)), max_classes=spec.get("max_classes"))
    adata = adata[pos].copy()
    adata.obs_names_make_unique()
    adata.obs["n_counts"] = np.asarray(adata.X.sum(1)).ravel()
    adata.obs[label_key] = adata.obs[label_key].astype(str).astype("category")
    batch_key = spec.get("batch_key")
    if batch_key and batch_key in adata.obs:
        adata.obs[batch_key] = adata.obs[batch_key].astype(str).astype("category")
    for c in adata.obs.columns:  # object columns (mixed types) break h5ad writing
        if adata.obs[c].dtype == object:
            adata.obs[c] = adata.obs[c].astype(str).astype("category")
    adata.uns["platonic_align"] = {
        "dataset": spec["name"], "species": spec.get("species", "human"), "regime": spec.get("regime", "id"),
        "label_key": label_key, "batch_key": batch_key or "", "source": src,
    }
    return adata


def probe_path(paths: Dict[str, Path], dataset: str) -> Path:
    return paths["probes"] / f"{dataset}.h5ad"


def prepare_dataset(spec: Dict[str, Any], paths: Dict[str, Path], overwrite: bool = False) -> Path:
    out = probe_path(paths, spec["name"])
    if out.exists() and not overwrite:
        log.info("probe %s exists; skipping (use --overwrite)", out)
        return out
    adata = build_probe(spec, paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    log.info("wrote %s: %d cells x %d genes, %d classes", out, adata.n_obs, adata.n_vars,
             adata.obs[spec.get("label_key", "cell_type")].nunique())
    return out


def load_probe(paths: Dict[str, Path], dataset: str):
    import anndata as ad

    p = probe_path(paths, dataset)
    if not p.exists():
        raise FileNotFoundError(f"probe {p} missing; run `platonic-align prepare-data --dataset {dataset}`")
    return ad.read_h5ad(p)
