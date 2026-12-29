"""Static figures (matplotlib, PNG) for alignment results.

Colour roles follow a fixed-order categorical palette (identity = model family, never
cycled) plus marker shapes as secondary encoding, and a single-hue sequential ramp
(magnitude) for heatmaps. Text stays in neutral inks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NAN_CELL = "#f2f2f2"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
              "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
FAMILY_ORDER = ["Geneformer", "scGPT", "scFoundation", "UCE", "TranscriptFormer", "baseline", "random-init"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def family_style(families: Sequence[str]) -> Dict[str, dict]:
    """Stable family -> (colour, marker); known families keep their slot whatever subset is plotted."""
    known = [f for f in FAMILY_ORDER]
    extra = sorted(set(f for f in families if f not in known))
    style = {}
    for i, f in enumerate(known + extra):
        style[f] = {"color": CATEGORICAL[i % len(CATEGORICAL)], "marker": MARKERS[i % len(MARKERS)]}
    return style


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL).with_extremes(bad=NAN_CELL)


def model_order(df: pd.DataFrame, specs: Optional[Dict[str, dict]] = None) -> list:
    fam = {}
    for r in df.itertuples():
        fam[r.model_a], fam[r.model_b] = r.family_a, r.family_b
    specs = specs or {}

    def key(m):
        f = fam.get(m) or ""
        fi = FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER)
        return (fi, f, float(specs.get(m, {}).get("n_params") or 0), m)

    return sorted(fam, key=key)


def heatmaps(df: pd.DataFrame, metric: str, mode: str, out: Path, order=None) -> Path:
    from .analysis.pairwise import alignment_matrix

    plt = _plt()
    order = order or model_order(df)
    mats = [alignment_matrix(df, metric, mode, v, order) for v in ("raw", "calibrated")]
    n = len(order)
    size = max(4.0, 0.42 * n + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1.0, size), constrained_layout=True)
    cmap = _seq_cmap()
    lo = min(0.0, np.nanmin(mats[0].to_numpy()))
    for ax, M, title in zip(axes, mats, ("raw", "null-calibrated")):
        A = M.to_numpy(dtype=float)
        im = ax.imshow(np.ma.masked_invalid(A), cmap=cmap, vmin=lo, vmax=1.0)
        ax.set_xticks(range(n), order, rotation=60, ha="right")
        ax.set_yticks(range(n), order)
        ax.grid(False)
        ax.set_title(f"{metric} ({mode}) - {title}", color=TEXT, loc="left")
        if n <= 18:
            for i in range(n):
                for j in range(n):
                    if np.isfinite(A[i, j]):
                        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                                color="#ffffff" if A[i, j] > 0.6 else TEXT)
    fig.colorbar(im, ax=axes, shrink=0.7, label="similarity")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def raw_vs_calibrated(df: pd.DataFrame, mode: str, out: Path) -> Path:
    plt = _plt()
    metrics = sorted(df.loc[df["mode"] == mode, "metric"].unique())
    cols = min(4, len(metrics))
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), squeeze=False, constrained_layout=True)
    for ax, m in zip(axes.flat, metrics):
        sub = df[(df["metric"] == m) & (df["mode"] == mode)]
        ax.scatter(sub["raw"], sub["calibrated"], s=22, color=CATEGORICAL[0], edgecolor="#ffffff", linewidth=0.6)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(m.replace("[", "\n[", 1), loc="left", fontsize=8)
        ax.set_xlabel("raw score")
        ax.set_ylabel("calibrated")
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle(f"Raw vs null-calibrated similarity per model pair ({mode})", x=0.01, ha="left", color=TEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def convergence(summary: pd.DataFrame, x: str, y: str, out: Path, xlabel: str, ylabel: str, title: str,
                logx: bool = False) -> Path:
    """One line per family through its models (sorted by x), markers by family, legend + family labels."""
    summary = summary.dropna(subset=[x, y])
    if summary.empty:  # e.g. scale plot when no model has n_params
        return out
    plt = _plt()
    style = family_style(summary["family"].dropna().unique())
    fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
    for fam, sub in summary.groupby("family", sort=False):
        sub = sub.sort_values(x)
        st = style[fam]
        if len(sub) > 1:
            ax.plot(sub[x], sub[y], color=st["color"], linewidth=2, zorder=2)
        ax.scatter(sub[x], sub[y], color=st["color"], marker=st["marker"], s=64, edgecolor="#ffffff",
                   linewidth=2, zorder=3, label=fam)
        for r in sub.itertuples():
            ax.annotate(r.model, (getattr(r, x), getattr(r, y)), textcoords="offset points", xytext=(5, 4),
                        fontsize=6.5, color=TEXT_2)
    if logx:
        ax.set_xscale("log")
    ax.axhline(0, color=TEXT_2, linewidth=0.8, zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def layer_grid(npz_path: Path, out: Path, title: str = "") -> Path:
    plt = _plt()
    d = np.load(npz_path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, key in zip(axes, ("S", "S_calibrated")):
        im = ax.imshow(d[key], cmap=_seq_cmap(), vmin=0, vmax=max(1e-6, float(np.nanmax(d["S"]))), origin="lower",
                       aspect="auto")
        ax.set_xticks(range(len(d["layers_b"])), d["layers_b"])
        ax.set_yticks(range(len(d["layers_a"])), d["layers_a"])
        ax.set_xlabel("layer (model B)")
        ax.set_ylabel("layer (model A)")
        ax.grid(False)
        ax.set_title(("raw " if key == "S" else "calibrated ") + title, loc="left")
    fig.colorbar(im, ax=axes, shrink=0.8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
