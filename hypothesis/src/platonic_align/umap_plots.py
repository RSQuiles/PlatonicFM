"""UMAP sanity plots: one UMAP per model embedding, one figure per colour key, saved per model in
results/<dataset>/figures/<model>/umap_<key>_<layer>.png.

For each model the stored embedding (final layer by default) is used as-is: optional PCA to
``n_pcs`` dimensions when wider, a kNN graph (``n_neighbors``, euclidean) and UMAP with a fixed
seed (scanpy). Coordinates are cached per (model, layer) so re-plotting with other colours is
instant. "Do cell types separate?" and "is the embedding dominated by source dataset /
sequencing depth?" can be judged per model; colours are chosen from the probe (not per model),
so the same category has the same colour in every model's figures.

Colours follow the plotting conventions of ``plotting.py``: at most 8 categorical hues in fixed
order (the 8 most frequent, or a chosen list); every other category is drawn in grey ("other")
underneath; numeric keys (e.g. n_counts)
use the single-hue sequential ramp on a log10 scale.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .plotting import CATEGORICAL, TEXT, _plt, _seq_cmap

log = logging.getLogger(__name__)
OTHER = "#cfcfcf"


def compute_umap(Z: np.ndarray, n_pcs: int = 50, n_neighbors: int = 15, seed: int = 0) -> np.ndarray:
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(np.asarray(Z, dtype=np.float32))
    rep = "X"
    if Z.shape[1] > n_pcs and Z.shape[0] > n_pcs:
        sc.pp.pca(a, n_comps=n_pcs, random_state=seed)
        rep = "X_pca"
    sc.pp.neighbors(a, n_neighbors=n_neighbors, use_rep=rep, random_state=seed)
    sc.tl.umap(a, random_state=seed)
    return np.asarray(a.obsm["X_umap"], dtype=np.float32)


def umap_coords(store, dataset: str, model: str, layer, cache_dir: Path, overwrite: bool = False,
                n_pcs: int = 50, n_neighbors: int = 15, seed: int = 0) -> pd.DataFrame:
    """DataFrame(cell, umap1, umap2) for one model's layer ('final' or an int); cached as parquet/csv."""
    from .analysis.pairwise import load_table, save_table

    L = store.resolve_layers(dataset, model, layer)[0]
    stem = cache_dir / f"{model}__layer{L:03d}__k{n_neighbors}_pc{n_pcs}_s{seed}"
    if not overwrite:
        try:
            return load_table(stem)
        except FileNotFoundError:
            pass
    Z = store.load(dataset, model, L)
    xy = compute_umap(Z, n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed)
    df = pd.DataFrame({"cell": store.cell_ids(dataset, model), "umap1": xy[:, 0], "umap2": xy[:, 1]})
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_table(df, stem)
    return df


def _categories(values: pd.Series, highlight: Optional[Sequence[str]], k: int) -> List[str]:
    if highlight:
        present = set(values.astype(str))
        return [h for h in highlight if h in present][:k]
    return list(values.astype(str).value_counts().index[:k])


def umap_grid(coords: Dict[str, pd.DataFrame], obs: pd.DataFrame, key: str, out: Path, titles: Dict[str, str],
              highlight: Optional[Sequence[str]] = None, suptitle: str = "") -> Path:
    plt = _plt()
    models = list(coords)
    ncol = min(4, len(models))
    nrow = int(np.ceil(len(models) / ncol))
    w, h = (4.6, 5.2) if len(models) == 1 else (3.1 * ncol, 3.0 * nrow + 0.8)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w, h), squeeze=False, layout="constrained")
    n_cells = max(len(c) for c in coords.values())
    size = float(np.clip(12000 / n_cells, 0.5, 6))
    numeric = pd.api.types.is_numeric_dtype(obs[key])
    if numeric:
        vals = np.log10(obs[key].astype(float).clip(lower=1))
        vmin, vmax = np.nanpercentile(vals, [1, 99])
    else:
        cats = _categories(obs[key], highlight, len(CATEGORICAL))
        colour = {c: CATEGORICAL[i] for i, c in enumerate(cats)}
        n_other = obs[key].astype(str).nunique() - len(cats)
    sc_handle = None
    for ax, m in zip(axes.ravel(), models):
        df = coords[m]
        v = obs.loc[df["cell"].to_numpy(), key]
        ax.set_title(titles.get(m, m), loc="left", fontsize=8, color=TEXT)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        x, y = df["umap1"].to_numpy(), df["umap2"].to_numpy()
        if numeric:
            sc_handle = ax.scatter(x, y, c=np.log10(v.astype(float).clip(lower=1)), cmap=_seq_cmap(), vmin=vmin,
                                   vmax=vmax, s=size, linewidths=0, rasterized=True)
        else:
            v = v.astype(str).to_numpy()
            rest = ~np.isin(v, cats)
            ax.scatter(x[rest], y[rest], c=OTHER, s=size, linewidths=0, rasterized=True)
            for c in cats:  # fixed order; highlighted categories drawn on top of the grey rest
                sel = v == c
                ax.scatter(x[sel], y[sel], c=colour[c], s=size * 1.3, linewidths=0, rasterized=True)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    if numeric:
        cb = fig.colorbar(sc_handle, ax=axes, shrink=0.6, pad=0.01)
        cb.set_label(f"log10 {key}", color=TEXT)
    else:
        from matplotlib.lines import Line2D

        handles = [Line2D([], [], marker="o", ls="", color=colour[c], label=c) for c in cats]
        if n_other > 0:
            handles.append(Line2D([], [], marker="o", ls="", color=OTHER, label=f"other ({n_other} categories)"))
        fig.legend(handles=handles, loc="outside lower center", ncol=min(2 if len(models) == 1 else 3, len(handles)),
                   fontsize=7,
                   frameon=False, labelcolor=TEXT)
    fig.suptitle(suptitle or f"UMAP per model, coloured by {key}", x=0.01, ha="left", color=TEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def run_umaps(store, dataset: str, models: Sequence[str], probe, results_dir: Path, layer="final",
              color: Optional[Sequence[str]] = None, highlight: Optional[Dict[str, Sequence[str]]] = None,
              overwrite: bool = False, n_pcs: int = 50, n_neighbors: int = 15, seed: int = 0) -> List[Path]:
    """Compute (or load cached) UMAPs for every model and write one grid figure per colour key."""
    meta = probe.uns.get("platonic_align", {})
    if not color:
        color = [k for k in (meta.get("label_key"), "tissue_general", meta.get("batch_key"), "n_counts")
                 if k and k in probe.obs]
    missing = [k for k in color if k not in probe.obs]
    if missing:
        raise KeyError(f"colour keys {missing} not in the probe obs (available: {list(probe.obs.columns)})")
    perf = {}
    try:
        from .analysis.pairwise import load_table

        p = load_table(results_dir / "performance")
        perf = p[p["is_final"]].set_index("model")["knn_macro_f1"].to_dict()
    except (FileNotFoundError, KeyError):
        pass

    coords, titles = {}, {}
    for m in models:
        if not store.exists(dataset, m):
            log.warning("%s/%s not extracted; skipped", dataset, m)
            continue
        try:
            coords[m] = umap_coords(store, dataset, m, layer, results_dir / "umap" / "coords", overwrite,
                                    n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed)
        except KeyError as e:  # requested layer not stored for this model
            log.warning("%s", e)
            continue
        md = store.meta(dataset, m)
        L = store.resolve_layers(dataset, m, layer)[0]
        t = f"{m}  (layer {L}/{md.final_layer}, d={md.dims[md.layers.index(L)]})"
        if m in perf and layer == "final":
            t += f"\nkNN macro-F1 {perf[m]:.2f}"
        titles[m] = t
        log.info("umap %s/%s layer %s done", dataset, m, L)
    if not coords:
        raise RuntimeError(f"no extracted models to plot for {dataset}")
    tag = "final" if layer == "final" else f"layer{layer}"
    outs = []
    for m in coords:
        for key in color:
            out = results_dir / "figures" / m / f"umap_{key}_{tag}.png"
            outs.append(umap_grid({m: coords[m]}, probe.obs, key, out, titles, (highlight or {}).get(key),
                                  suptitle=f"{dataset} / {m}: UMAP ({tag} layer), coloured by {key}"))
    return outs
