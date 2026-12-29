"""All-pairs calibrated alignment between models on one probe dataset.

Two modes per metric:

* ``final``: model-own (final-layer) embeddings, scalar calibration (Algorithm 1)
* ``grid:<agg>``: selected layers of both models, aggregation-aware calibration of the
  aggregate (Algorithm 2; default agg = max, i.e. best-matching layer pair)

All pairs share one set of K permutations (seeded), and by default one global set of
cells (embedded by every model), so scores are comparable across pairs.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from ..calibration import calibrate_layers, make_permutations, null_distribution, summarize
from ..embeddings.store import EmbeddingStore, common_cells
from ..metrics import get_metric, metric_label
from .multitest import correct

log = logging.getLogger(__name__)


def _device(name: str) -> str:
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA unavailable; falling back to CPU")
        return "cpu"
    return name


def _pairs(models: Sequence[str], symmetric: bool):
    return itertools.combinations(models, 2) if symmetric else itertools.permutations(models, 2)


def run_alignment(store: EmbeddingStore, dataset: str, cfg: Dict[str, Any], models: Optional[Sequence[str]] = None,
                  model_specs: Optional[Dict[str, dict]] = None, out_dir: Optional[Path] = None) -> pd.DataFrame:
    device = _device(cfg.get("device", "cuda"))
    K, alpha, seed = int(cfg.get("K", 500)), float(cfg.get("alpha", 0.05)), int(cfg.get("seed", 0))
    models = list(models or store.models(dataset))
    if len(models) < 2:
        raise ValueError(f"need >= 2 models with embeddings for {dataset}, found {models}")
    model_specs = model_specs or {}
    metas = {m: store.meta(dataset, m) for m in models}

    if cfg.get("cell_set", "global") == "global":
        global_cells = common_cells(store, dataset, models)
        log.info("%d cells embedded by all %d models", len(global_cells), len(models))
    rows: List[dict] = []
    grid_dir = (out_dir / "grids") if out_dir else None

    def cells_for(a, b):
        return global_cells if cfg.get("cell_set", "global") == "global" else common_cells(store, dataset, [a, b])

    perm_cache: Dict[int, torch.Tensor] = {}

    def perms_for(n):
        if n not in perm_cache:
            perm_cache[n] = make_permutations(n, K, seed).to(device)
        return perm_cache[n]

    def base_row(a, b, m, mode, n):
        return {"dataset": dataset, "model_a": a, "model_b": b,
                "family_a": metas[a].extra.get("family"), "family_b": metas[b].extra.get("family"),
                "metric": metric_label(m), "metric_name": m.name, "metric_family": m.family, "mode": mode, "n": n}

    # ---- final-layer, scalar calibration ---------------------------------------------
    for mspec in cfg.get("metrics", {}).get("final", []):
        mspec = dict(mspec)
        m = get_metric(mspec.pop("name"), device=device, **mspec)
        states: Dict[tuple, Any] = {}

        def state(model, cells):
            key = (model, len(cells))
            if key not in states:
                X = store.load(dataset, model, metas[model].final_layer, cells=cells)
                states[key] = m.prepare(X)
            return states[key]

        for a, b in _pairs(models, m.symmetric):
            cells = cells_for(a, b)
            sa, sb = state(a, cells), state(b, cells)
            obs = m.score(sa, sb)
            res = summarize(obs, null_distribution(m, sa, sb, perms_for(len(cells))), alpha, m.smax)
            rows.append({**base_row(a, b, m, "final", len(cells)), **res.to_dict(),
                         "layer_a": metas[a].final_layer, "layer_b": metas[b].final_layer})
            log.info("[final] %-12s %s vs %s: raw %.3f cal %.3f p %.3g", m.name, a, b, res.raw, res.calibrated,
                     res.p_value)
        del states  # free n x n structures before the next metric

    # ---- layer grid, aggregation-aware calibration ------------------------------------
    grid = cfg.get("grid", {})
    if grid.get("enabled", False):
        agg = grid.get("agg", "max")
        for mspec in cfg.get("metrics", {}).get("grid", []):
            mspec = dict(mspec)
            m = get_metric(mspec.pop("name"), device=device, **mspec)
            for a, b in _pairs(models, m.symmetric):
                cells = cells_for(a, b)
                la = store.resolve_layers(dataset, a, model_specs.get(a, {}).get("analysis_layers", grid.get("layers", "all")))
                lb = store.resolve_layers(dataset, b, model_specs.get(b, {}).get("analysis_layers", grid.get("layers", "all")))
                XA = [store.load(dataset, a, l, cells=cells) for l in la]
                XB = [store.load(dataset, b, l, cells=cells) for l in lb]
                res = calibrate_layers(m, XA, XB, agg=agg, alpha=alpha, perms=perms_for(len(cells)),
                                       layers_a=la, layers_b=lb)
                ba, bb = res.best_pair
                rows.append({**base_row(a, b, m, f"grid:{agg}", len(cells)), **res.aggregate.to_dict(),
                             "layer_a": la[ba], "layer_b": lb[bb], "n_layers_a": len(la), "n_layers_b": len(lb)})
                if grid_dir is not None:
                    d = grid_dir / metric_label(m)
                    d.mkdir(parents=True, exist_ok=True)
                    np.savez(d / f"{a}__{b}.npz", S=res.S, S_calibrated=res.S_calibrated,
                             layers_a=np.array(la), layers_b=np.array(lb))
                log.info("[grid ] %-12s %s vs %s: raw %.3f cal %.3f (best %s/%s)", m.name, a, b,
                         res.aggregate.raw, res.aggregate.calibrated, la[ba], lb[bb])

    df = correct(pd.DataFrame(rows))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_table(df, out_dir / "alignment")
    return df


def save_table(df: pd.DataFrame, stem: Path) -> Path:
    try:
        p = stem.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    except ImportError:
        p = stem.with_suffix(".csv")
        df.to_csv(p, index=False)
    return p


def load_table(stem: Path) -> pd.DataFrame:
    for suf, fn in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        if stem.with_suffix(suf).exists():
            return fn(stem.with_suffix(suf))
    raise FileNotFoundError(f"{stem}.parquet/.csv not found")


def alignment_matrix(df: pd.DataFrame, metric: str, mode: str = "final", value: str = "calibrated",
                     order: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Square model x model matrix of ``value`` (diagonal = NaN). Symmetric metrics are mirrored."""
    sub = df[(df["metric"] == metric) & (df["mode"] == mode)]
    models = list(order) if order is not None else sorted(set(sub["model_a"]) | set(sub["model_b"]))
    M = pd.DataFrame(np.nan, index=models, columns=models)
    for r in sub.itertuples():
        if r.model_a in M.index and r.model_b in M.columns:
            M.loc[r.model_a, r.model_b] = getattr(r, value)
            if pd.isna(M.loc[r.model_b, r.model_a]):
                M.loc[r.model_b, r.model_a] = getattr(r, value)
    return M


def alignment_to_reference(df: pd.DataFrame, metric: str, mode: str = "final", value: str = "calibrated",
                           reference: str = "mean_others", exclude_families: Sequence[str] = ()) -> pd.Series:
    """Per-model alignment summary: to a named reference model, or the mean over the other (trained) models."""
    M = alignment_matrix(df, metric, mode, value)
    fam = {}
    for r in df.itertuples():
        fam[r.model_a], fam[r.model_b] = r.family_a, r.family_b
    if reference != "mean_others":
        return M[reference].drop(reference, errors="ignore")
    cols = [c for c in M.columns if fam.get(c) not in set(exclude_families)]
    return pd.Series({m: M.loc[m, [c for c in cols if c != m]].mean() for m in M.index})
