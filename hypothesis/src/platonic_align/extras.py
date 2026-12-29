"""Optional descriptors from Edamadaka et al. (2025): intrinsic dimension and information imbalance."""

from __future__ import annotations

import numpy as np
import torch

from .metrics.base import as_tensor


def _sqdist_chunks(X: torch.Tensor, chunk: int = 2048):
    sq = (X * X).sum(1)
    for s in range(0, X.shape[0], chunk):
        e = min(s + chunk, X.shape[0])
        D = torch.clamp(sq[s:e, None] - 2 * X[s:e] @ X.T + sq[None, :], min=0.0)
        D[torch.arange(e - s), torch.arange(s, e)] = float("inf")
        yield s, e, D


def twonn_id(X, discard: float = 0.1, device=None) -> float:
    """TwoNN intrinsic dimension (Facco et al. 2017): MLE d = N / sum(log(r2/r1)), top `discard` ratios dropped."""
    X = as_tensor(X, device=device)
    mu = []
    for _, _, D in _sqdist_chunks(X):
        r = torch.sqrt(D.topk(2, dim=1, largest=False).values)
        mu.append((r[:, 1] / r[:, 0].clamp_min(1e-12)).cpu())
    mu = torch.cat(mu).numpy()
    mu = np.sort(mu[np.isfinite(mu) & (mu > 1)])
    mu = mu[: int(len(mu) * (1 - discard))]
    return float(len(mu) / np.log(mu).sum()) if len(mu) else float("nan")


def information_imbalance(X, Y, device=None) -> float:
    """Delta(X -> Y) = (2/N) * mean rank in Y of each point's nearest neighbour in X (Glielmo et al. 2022).

    ~0: X's neighbourhoods are predictive of Y's; ~1: X carries no information about Y.
    """
    X, Y = as_tensor(X, device=device), as_tensor(Y, device=device)
    n = X.shape[0]
    nnx = torch.cat([D.argmin(1) for _, _, D in _sqdist_chunks(X)])
    ranks = []
    for s, e, DY in _sqdist_chunks(Y):
        target = DY[torch.arange(e - s), nnx[s:e]]
        ranks.append((DY < target[:, None]).sum(1).float() + 1.0)  # rank 1 = nearest
    return float(2.0 / n * torch.cat(ranks).mean())
