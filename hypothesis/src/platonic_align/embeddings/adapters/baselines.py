"""Parameter-free and classical baselines (single 'layer' each).

methods:
  pca          log-normalise -> HVGs -> scale -> PCA(n_components)
  hvg          log-normalised HVG expression itself (the 'data' representation)
  random_proj  Gaussian random projection of log-normalised expression (all genes)
  scvi         scVI latent (needs scvi-tools; trained on the probe set itself)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Adapter, ExtractionResult, register


def _lognorm(adata, target_sum=1e4):
    X = sp.csr_matrix(adata.X, dtype=np.float32)
    s = np.asarray(X.sum(1)).ravel()
    X = sp.diags(target_sum / np.maximum(s, 1)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def _hvg(X: sp.csr_matrix, n_top: int) -> np.ndarray:
    """Seurat-style dispersion ranking on log-normalised data (normalised dispersion within mean bins)."""
    mean = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    var = np.maximum(sq - mean**2, 0)
    disp = np.log(np.where(mean > 0, var / np.maximum(mean, 1e-12), 1e-12) + 1e-12)
    bins = np.digitize(mean, np.quantile(mean[mean > 0], np.linspace(0, 1, 21)[1:-1])) if (mean > 0).any() else np.zeros_like(mean)
    z = np.zeros_like(disp)
    for b in np.unique(bins):
        m = bins == b
        sd = disp[m].std()
        z[m] = (disp[m] - disp[m].mean()) / (sd if sd > 0 else 1.0)
    z[mean <= 0] = -np.inf
    return np.argsort(-z)[: min(n_top, X.shape[1])]


@register("baselines")
class BaselineAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        method = self.spec["method"]
        rng = np.random.default_rng(self.seed)
        if method == "scvi":
            Z = self._scvi(adata)
        else:
            X = _lognorm(adata)
            if method == "random_proj":
                d = int(self.spec.get("n_components", 512))
                R = rng.normal(size=(X.shape[1], d)).astype(np.float32) / np.sqrt(d)
                Z = np.asarray(X @ R)
            else:
                idx = _hvg(X, int(self.spec.get("n_hvg", 2000)))
                H = X[:, idx].toarray()
                if method == "hvg":
                    Z = H
                elif method == "pca":
                    H = (H - H.mean(0)) / np.maximum(H.std(0), 1e-6)
                    H = np.clip(H, -10, 10)
                    U, S, _ = np.linalg.svd(H - H.mean(0), full_matrices=False)
                    k = int(self.spec.get("n_components", 50))
                    Z = U[:, :k] * S[:k]
                else:
                    raise ValueError(f"unknown baseline method {method!r}")
        return ExtractionResult(layers={0: np.asarray(Z, dtype=np.float32)}, cell_ids=list(adata.obs_names),
                                final_layer=0, pooling=method)

    def _scvi(self, adata):
        import scvi

        a = adata.copy()
        a.layers["counts"] = a.X.copy()
        batch_key = a.uns.get("platonic_align", {}).get("batch_key") or None
        scvi.model.SCVI.setup_anndata(a, layer="counts", batch_key=batch_key if batch_key in a.obs else None)
        model = scvi.model.SCVI(a, n_latent=int(self.spec.get("n_latent", 30)))
        model.train(max_epochs=int(self.spec.get("max_epochs", 200)), accelerator="auto")
        return model.get_latent_representation()
