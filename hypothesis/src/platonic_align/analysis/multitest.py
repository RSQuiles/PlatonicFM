"""Multiplicity correction over model pairs (Holm 1979; Benjamini-Hochberg 1995)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def correct(df: pd.DataFrame, by=("metric", "mode"), col: str = "p_value") -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = np.nan
    df["p_bh"] = np.nan
    for _, idx in df.groupby(list(by)).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, col].to_numpy())
        df.loc[idx, "p_bh"] = bh(df.loc[idx, col].to_numpy())
    return df
