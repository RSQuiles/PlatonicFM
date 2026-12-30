"""Command-line interface:  platonic-align [--config-dir DIR] <command> ...

  list           models / datasets / which embeddings exist
  status         which (model, dataset) embeddings exist for a selection (exit 1 if any missing)
  check          are all checkpoints, repos, probes and conda envs present? (run before submitting)
  prepare-data   build probe datasets (raw counts, identical cells for every model)
  extract        embed one probe dataset with one model (run inside that model's env)
  slurm          render/submit extraction or analysis jobs
  evaluate       downstream performance per model (kNN / linear probe)
  align          all-pairs null-calibrated alignment (scalar + aggregation-aware)
  extras         intrinsic dimension and information imbalance
  plot           figures from results/
  umap           UMAP of every model's embedding (sanity check), one grid per colour key
  sanity         synthetic replication of the width / depth confounder checks
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import typer

from . import config as C

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
slurm_app = typer.Typer(no_args_is_help=True, help="SLURM job rendering / submission")
app.add_typer(slurm_app, name="slurm")

_STATE = {"config_dir": None}


@app.callback()
def main(config_dir: Optional[Path] = typer.Option(None, help="directory with models/datasets/analysis/paths yaml"),
         verbose: bool = typer.Option(False, "-v", "--verbose")):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S", force=True)
    _STATE["config_dir"] = config_dir


def _cd():
    return _STATE["config_dir"]


def _split(s: Optional[str], universe: List[str]) -> List[str]:
    if s is None or s == "all":
        return list(universe)
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in universe]
    if bad:
        raise typer.BadParameter(f"unknown: {bad}; known: {universe}")
    return out


def _store():
    from .embeddings.store import EmbeddingStore

    return EmbeddingStore(C.load_paths(_cd())["embeddings"])


@app.command("list")
def list_cmd():
    """Show configured models and datasets, and which (dataset, model) embeddings exist."""
    models, datasets = C.load_models(_cd()), C.load_datasets(_cd())
    store = _store()
    typer.echo(f"{'model':32s} {'family':18s} {'env':18s} " + " ".join(f"{d[:14]:>14s}" for d in datasets))
    for m, spec in models.items():
        cells = " ".join(f"{('yes' if store.exists(d, m) else '-'):>14s}" for d in datasets)
        typer.echo(f"{m:32s} {str(spec.get('family')):18s} {str(spec.get('env')):18s} {cells}")


@app.command()
def check(models: str = typer.Option("all"), datasets: str = typer.Option("all"), envs: bool = True,
          only_missing: bool = False):
    """Verify every file an extraction needs exists here (offline clusters fail late otherwise)."""
    from .check import conda_envs, run_check

    specs, dsets = C.load_models(_cd()), C.load_datasets(_cd())
    specs = {m: specs[m] for m in _split(models, list(specs))}
    dsets = {d: dsets[d] for d in _split(datasets, list(dsets))}
    env_names = conda_envs() if envs else None
    rows = run_check(specs, dsets, C.load_paths(_cd()), env_names)
    for r in rows:
        if r["ok"] and only_missing:
            continue
        typer.echo(f"{'OK     ' if r['ok'] else 'MISSING'}  {r['scope']:28s} {r['item']:15s} {r['path']}")
    if envs and env_names is None:
        typer.echo("(conda not found: env names not checked)")
    n_bad = sum(not r["ok"] for r in rows)
    typer.echo(f"{n_bad} missing of {len(rows)} checked")
    raise typer.Exit(code=1 if n_bad else 0)


@app.command("prepare-data")
def prepare_data(dataset: str = typer.Option("all"), overwrite: bool = False):
    """Build probe datasets from datasets.yaml."""
    from .data import prepare_dataset

    specs = C.load_datasets(_cd())
    paths = C.load_paths(_cd())
    for d in _split(dataset, list(specs)):
        p = prepare_dataset(specs[d], paths, overwrite=overwrite)
        typer.echo(f"{d}: {p}")


@app.command()
def extract(model: str = typer.Option(...), dataset: str = typer.Option(...), device: str = "cuda",
            overwrite: bool = False):
    """Embed one probe dataset with one model (all stored layers)."""
    from .embeddings.extract import run_extraction

    typer.echo(run_extraction(model, dataset, _cd(), device=device, overwrite=overwrite))


@slurm_app.command("extract")
def slurm_extract(models: str = typer.Option("all"), datasets: str = typer.Option("all"), dry_run: bool = False,
                  overwrite: bool = False, skip_existing: bool = True,
                  group: str = typer.Option("pair", help="pair: one job per (model, dataset); model: one job per "
                                                          "model, datasets in sequence; all: a single job"),
                  time: Optional[str] = typer.Option(None, help="time limit for every job (default: slurm.yaml; "
                                                                "grouped jobs sum the per-step limits)"),
                  local: bool = typer.Option(False, help="run here, in sequence (group=all), e.g. in an "
                                                         "interactive GPU session, instead of submitting")):
    """Render/submit extraction jobs; each step activates its model's own env."""
    from .slurm import submit_extractions
    from .slurm.launcher import GROUPS

    if group not in GROUPS:
        raise typer.BadParameter(f"--group must be one of {GROUPS}")
    if local and group != "pair":
        typer.echo(f"--local runs every step in sequence here; ignoring --group {group}")
    if local and time:
        typer.echo("--local: ignoring --time")
    specs = C.load_models(_cd())
    chosen = {m: specs[m] for m in _split(models, list(specs))}
    ds = _split(datasets, list(C.load_datasets(_cd())))
    pairs = [(m, d) for m in chosen for d in ds]
    if skip_existing and not overwrite:
        store = _store()
        done = [(m, d) for m, d in pairs if store.exists(d, m)]
        if done:
            typer.echo(f"skipping {len(done)} already extracted: " + ", ".join(f"{m}/{d}" for m, d in done))
        pairs = [x for x in pairs if x not in done]
    if not pairs:
        typer.echo("nothing to extract")
        return
    import subprocess

    try:
        jobs = submit_extractions(chosen, ds, _cd(), dry_run=dry_run, overwrite=overwrite, group=group, pairs=pairs,
                                  time=time, local=local)
    except subprocess.CalledProcessError as e:
        typer.echo(f"local extraction finished with failures (exit {e.returncode}); see the summary above")
        raise typer.Exit(e.returncode)
    except KeyboardInterrupt:
        typer.echo("\ninterrupted: finished (model, dataset) pairs are kept; re-run to continue")
        raise typer.Exit(130)
    mode = "local" if local else f"group={group}"
    typer.echo(f"{len(jobs)} job(s), {len(pairs)} extraction(s), {mode}" + (" [dry run]" if dry_run else ""))
    for p in jobs:
        typer.echo(p)


@slurm_app.command("analysis")
def slurm_analysis(datasets: str = typer.Option("all"), models: Optional[str] = None, env: str = "platonic_align",
                   dry_run: bool = False,
                   group: str = typer.Option("dataset", help="dataset: one job per dataset; all: one job, "
                                                             "datasets in sequence"),
                   time: Optional[str] = typer.Option(None, help="time limit (default: slurm.yaml `analysis:`; "
                                                                 "group=all multiplies it by the datasets)")):
    """GPU job(s) running evaluate -> align -> extras -> plot per dataset (on --models, default: all extracted)."""
    from .slurm import submit_analysis
    from .slurm.launcher import ANALYSIS_GROUPS

    if group not in ANALYSIS_GROUPS:
        raise typer.BadParameter(f"--group must be one of {ANALYSIS_GROUPS}")
    ms = _split(models, list(C.load_models(_cd()))) if models else None
    for p in submit_analysis(_split(datasets, list(C.load_datasets(_cd()))), env, _cd(), dry_run=dry_run, models=ms,
                             group=group, time=time):
        typer.echo(p)


@app.command()
def status(models: str = typer.Option("all"), datasets: str = typer.Option("all")):
    """Which (model, dataset) embeddings exist; exits 1 if any is missing."""
    specs, dsets = C.load_models(_cd()), C.load_datasets(_cd())
    ms, ds = _split(models, list(specs)), _split(datasets, list(dsets))
    store = _store()
    missing = 0
    typer.echo(f"{'model':32s} " + " ".join(f"{d[:18]:>18s}" for d in ds))
    for m in ms:
        cells = []
        for d in ds:
            if store.exists(d, m):
                meta = store.meta(d, m)
                cells.append(f"{f'ok {len(meta.layers)}L {meta.n_cells}c':>18s}")
            else:
                missing += 1
                cells.append(f"{'MISSING':>18s}")
        typer.echo(f"{m:32s} " + " ".join(cells))
    typer.echo(f"{len(ms) * len(ds) - missing}/{len(ms) * len(ds)} extracted")
    if missing:
        raise typer.Exit(1)


def _analysis_cfg(path: Optional[Path]):
    return C.load_yaml(path or C.config_path("analysis.yaml", _cd()))


def _models_for(dataset: str, models: Optional[str]) -> List[str]:
    have = _store().models(dataset)
    return _split(models, have) if models else have


@app.command()
def evaluate(dataset: str = typer.Option(...), models: Optional[str] = None, all_layers: bool = False):
    """kNN / linear-probe performance of each model's embedding (final layer by default)."""
    from .analysis.pairwise import save_table
    from .data import load_probe
    from .evaluation import evaluate_models

    paths = C.load_paths(_cd())
    df = evaluate_models(_store(), dataset, load_probe(paths, dataset), _models_for(dataset, models),
                         layer="all" if all_layers else "final")
    out = paths["results"] / dataset
    out.mkdir(parents=True, exist_ok=True)
    typer.echo(save_table(df, out / "performance"))
    typer.echo(df[["model", "layer", "knn_macro_f1", "linear_macro_f1"]].to_string(index=False))


@app.command()
def align(dataset: str = typer.Option(...), models: Optional[str] = None, analysis_config: Optional[Path] = None,
          K: Optional[int] = None, device: Optional[str] = None, no_grid: bool = False):
    """All-pairs null-calibrated similarity (final layer + aggregation-aware layer grid)."""
    from .analysis import run_alignment

    cfg = _analysis_cfg(analysis_config)
    if K is not None:
        cfg["K"] = K
    if device is not None:
        cfg["device"] = device
    if no_grid:
        cfg.setdefault("grid", {})["enabled"] = False
    out = C.load_paths(_cd())["results"] / dataset
    df = run_alignment(_store(), dataset, cfg, _models_for(dataset, models), C.load_models(_cd()), out_dir=out)
    (out / "analysis_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    summ = df.groupby(["metric", "mode"])[["raw", "calibrated"]].mean().round(3)
    typer.echo(summ.to_string())


@app.command()
def extras(dataset: str = typer.Option(...), models: Optional[str] = None, device: str = "cpu",
           info_imbalance: bool = True):
    """TwoNN intrinsic dimension per model (final layer) and pairwise information imbalance."""
    import pandas as pd

    from .analysis.pairwise import save_table
    from .embeddings.store import common_cells
    from .extras import information_imbalance, twonn_id

    store = _store()
    ms = _models_for(dataset, models)
    cells = common_cells(store, dataset, ms)
    Z = {m: store.load(dataset, m, store.meta(dataset, m).final_layer, cells=cells) for m in ms}
    out = C.load_paths(_cd())["results"] / dataset
    out.mkdir(parents=True, exist_ok=True)
    ids = pd.DataFrame([{"model": m, "dim": Z[m].shape[1], "twonn_id": twonn_id(Z[m], device=device)} for m in ms])
    save_table(ids, out / "intrinsic_dim")
    typer.echo(ids.to_string(index=False))
    if info_imbalance:
        rows = [{"from": a, "to": b, "delta": information_imbalance(Z[a], Z[b], device=device)}
                for a in ms for b in ms if a != b]
        save_table(pd.DataFrame(rows), out / "information_imbalance")


@app.command()
def plot(dataset: str = typer.Option(...), reference: str = "mean_others"):
    """Heatmaps, raw-vs-calibrated, alignment vs scale and vs performance."""
    import pandas as pd

    from . import plotting as P
    from .analysis.pairwise import alignment_to_reference, load_table

    paths = C.load_paths(_cd())
    res = paths["results"] / dataset
    fig = res / "figures"
    df = load_table(res / "alignment")
    specs = C.load_models(_cd())
    order = P.model_order(df, specs)
    try:
        perf = load_table(res / "performance")
        perf = perf[perf["is_final"]].set_index("model")
    except FileNotFoundError:
        perf = None
    exclude = _analysis_cfg(None).get("exclude_from_reference_families", ["baseline", "random-init"])
    for (metric, mode), _ in df.groupby(["metric", "mode"]):
        tag = f"{metric}_{mode}".replace(":", "-").replace("[", "_").replace("]", "").replace(",", "_").replace("=", "")
        P.heatmaps(df, metric, mode, fig / f"heatmap_{tag}.png", order)
        ref = alignment_to_reference(df, metric, mode, "calibrated", reference, exclude)
        summ = pd.DataFrame({"model": ref.index, "alignment": ref.values})
        summ["family"] = summ["model"].map(lambda m: specs.get(m, {}).get("family"))
        summ["n_params"] = summ["model"].map(lambda m: specs.get(m, {}).get("n_params"))
        ylabel = f"calibrated {metric} to {'other trained models (mean)' if reference == 'mean_others' else reference}"
        P.convergence(summ, "n_params", "alignment", fig / f"scale_{tag}.png", "parameters", ylabel,
                      f"Alignment vs model size - {dataset}", logx=True)
        if perf is not None:
            summ["performance"] = summ["model"].map(perf["knn_macro_f1"])
            P.convergence(summ, "performance", "alignment", fig / f"performance_{tag}.png",
                          "kNN macro-F1 (label prediction)", ylabel, f"Alignment vs performance - {dataset}")
    for mode in df["mode"].unique():
        P.raw_vs_calibrated(df, mode, fig / f"raw_vs_calibrated_{mode.replace(':', '-')}.png")
    typer.echo(f"figures in {fig}")


@app.command()
def umap(dataset: str = typer.Option(...), models: Optional[str] = None,
         layer: str = typer.Option("final", help="'final' or a layer index (negative = from the end)"),
         color: Optional[str] = typer.Option(None, help="obs columns to colour by, comma-separated "
                                                        "(default: label key, tissue_general, batch key, n_counts)"),
         highlight: Optional[str] = typer.Option(None, help="categories to colour for the first colour key, "
                                                            "comma-separated (default: the 8 most frequent)"),
         n_neighbors: int = 15, n_pcs: int = 50, seed: int = 0, overwrite: bool = False):
    """UMAP of each model's embedding, small multiples per colour key (results/<dataset>/figures/umap/)."""
    from .data import load_probe
    from .umap_plots import run_umaps

    paths = C.load_paths(_cd())
    ms = _split(models, list(C.load_models(_cd()))) if models else _store().models(dataset)
    cols = [c.strip() for c in color.split(",")] if color else None
    probe = load_probe(paths, dataset)
    hl = None
    if highlight:  # applies to the first colour key (default: the label key)
        key = cols[0] if cols else probe.uns.get("platonic_align", {}).get("label_key", "cell_type")
        hl = {key: [h.strip() for h in highlight.split(",") if h.strip()]}
    outs = run_umaps(_store(), dataset, ms, probe, paths["results"] / dataset,
                     layer=layer if layer == "final" else int(layer), color=cols, highlight=hl, overwrite=overwrite,
                     n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed)
    for p in outs:
        typer.echo(p)


@slurm_app.command("umap")
def slurm_umap(datasets: str = typer.Option("all"), models: Optional[str] = None, env: str = "platonic_align",
               layer: str = "final", dry_run: bool = False):
    """One CPU job running `umap` for each dataset in sequence."""
    from .slurm.launcher import submit_umap

    ms = _split(models, list(C.load_models(_cd()))) if models else None
    typer.echo(submit_umap(_split(datasets, list(C.load_datasets(_cd()))), env, _cd(), dry_run=dry_run, models=ms,
                           layer=layer))


@app.command()
def sanity(out: Optional[Path] = None, K: int = 199, device: str = "cpu"):
    """Synthetic H0 checks (Groger et al. Fig. 3 / 6): raw drifts with d/n and depth, calibrated stays ~0."""
    import numpy as np
    import pandas as pd

    from .calibration import calibrate, calibrate_layers
    from .metrics import get_metric

    out = out or C.load_paths(_cd())["results"] / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    n = 256
    for name in ("cka_linear", "cka_rbf", "mknn", "cknna", "rsa"):
        m = get_metric(name, device=device, **({"k": 10} if name in ("mknn", "cknna") else {}))
        for d in (32, 128, 256, 512):
            X, Y = rng.normal(size=(n, d)), rng.normal(size=(n, d))
            r = calibrate(m, X, Y, K=K, seed=d)
            rows.append({"test": "width", "metric": name, "d_over_n": d / n, "raw": r.raw, "calibrated": r.calibrated,
                         "p": r.p_value})
    m = get_metric("cka_linear", device=device)
    for L in (1, 4, 8, 16):
        XL = [rng.normal(size=(128, 64)) for _ in range(L)]
        YL = [rng.normal(size=(128, 64)) for _ in range(L)]
        r = calibrate_layers(m, XL, YL, agg="max", K=K, seed=L)
        rows.append({"test": "depth", "metric": "cka_linear", "layers": L, "raw": r.aggregate.raw,
                     "calibrated": r.aggregate.calibrated, "p": r.aggregate.p_value})
    df = pd.DataFrame(rows)
    df.to_csv(out / "sanity.csv", index=False)
    typer.echo(df.round(3).to_string(index=False))


if __name__ == "__main__":
    app()
