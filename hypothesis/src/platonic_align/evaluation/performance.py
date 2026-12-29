"""Downstream performance of each model's (final-layer) embedding: the x-axis of convergence plots.

Cross-validated kNN classification (cosine, k=15) and a linear probe (standardised
logistic regression) of the probe label (cell type, or perturbation for Perturb-seq).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..embeddings.store import EmbeddingStore

log = logging.getLogger(__name__)


def evaluate_embedding(Z: np.ndarray, y: np.ndarray, k: int = 15, folds: int = 5, seed: int = 0,
                       linear: bool = True) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    vc = pd.Series(y).value_counts()
    ok = np.isin(y, vc[vc >= folds].index)
    Z, y = Z[ok], y[ok]
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pred_knn = np.empty_like(y)
    pred_lin = np.empty_like(y)
    for tr, te in skf.split(Z, y):
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(Z[tr], y[tr])
        pred_knn[te] = knn.predict(Z[te])
        if linear:
            lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            pred_lin[te] = lin.fit(Z[tr], y[tr]).predict(Z[te])
    out = {"n_cells": int(len(y)), "n_classes": int(len(np.unique(y))),
           "knn_acc": accuracy_score(y, pred_knn), "knn_macro_f1": f1_score(y, pred_knn, average="macro")}
    if linear:
        out.update(linear_acc=accuracy_score(y, pred_lin), linear_macro_f1=f1_score(y, pred_lin, average="macro"))
    return out


def evaluate_models(store: EmbeddingStore, dataset: str, probe, models: Optional[Sequence[str]] = None,
                    layer="final", linear: bool = True, seed: int = 0) -> pd.DataFrame:
    label_key = probe.uns["platonic_align"]["label_key"]
    labels = probe.obs[label_key].astype(str)
    rows = []
    for m in models or store.models(dataset):
        meta = store.meta(dataset, m)
        cells = store.cell_ids(dataset, m)
        y = labels.loc[cells].to_numpy()
        for l in store.resolve_layers(dataset, m, layer):
            Z = store.load(dataset, m, l)
            r = evaluate_embedding(Z, y, linear=linear, seed=seed)
            rows.append({"dataset": dataset, "model": m, "layer": l, "is_final": l == meta.final_layer,
                         "family": meta.extra.get("family"), "n_params": meta.extra.get("n_params"),
                         "dim": Z.shape[1], **r})
            log.info("%s layer %s: kNN macro-F1 %.3f", m, l, r["knn_macro_f1"])
    return pd.DataFrame(rows)
