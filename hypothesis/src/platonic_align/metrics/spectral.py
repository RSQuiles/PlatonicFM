"""Spectral metrics (Groger et al. 2026, App. B.2.1): linear / RBF / unbiased CKA, SVCCA, PWCCA.

Gram-based metrics keep an n x n matrix per representation; a null draw relabels it
(K[perm][:, perm]) which is O(n^2) and independent of the width d. CCA-type metrics
keep an orthonormal basis of the SVD-reduced representation; a null draw is a small
p x q SVD of Q_X^T Q_Y[perm].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .base import Metric, as_tensor, center, center_gram, permute_square


@dataclass
class GramState:
    Kc: torch.Tensor  # centred Gram / kernel matrix
    norm: float


class _GramCKA(Metric):
    family = "spectral"

    def kernel(self, X: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def prepare(self, X) -> GramState:
        X = center(as_tensor(X, device=self.device))
        Kc = center_gram(self.kernel(X))
        return GramState(Kc=Kc, norm=float(torch.linalg.norm(Kc)))

    def score(self, sx: GramState, sy: GramState, perm=None) -> float:
        num = (sx.Kc * permute_square(sy.Kc, perm)).sum()
        den = sx.norm * sy.norm
        return float(num / den) if den > 0 else 0.0


class LinearCKA(_GramCKA):
    """CKA_lin = ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)   (= RV coefficient)."""

    name = "cka_linear"

    def kernel(self, X):
        return X @ X.T


class RBFCKA(_GramCKA):
    """Kernel CKA with k(x, x') = exp(-||x-x'||^2 / (2 sigma^2)), sigma = sigma_frac * median distance."""

    name = "cka_rbf"

    def __init__(self, sigma_frac: float = 1.0, device: Optional[str] = None):
        super().__init__(device)
        self.sigma_frac = sigma_frac

    def params(self):
        return {"sigma_frac": self.sigma_frac}

    def kernel(self, X):
        sq = (X * X).sum(1)
        D = torch.clamp(sq[:, None] - 2 * X @ X.T + sq[None, :], min=0.0)
        n = D.shape[0]
        off = D[~torch.eye(n, dtype=torch.bool, device=D.device)]
        if off.numel() > 4_000_000:  # median of a random subset is plenty
            g = torch.Generator(device="cpu").manual_seed(0)
            sel = torch.randint(off.numel(), (4_000_000,), generator=g).to(off.device)
            off = off[sel]
        med = torch.sqrt(off.median())
        sigma = self.sigma_frac * med
        if sigma <= 0:
            sigma = torch.tensor(1.0, device=D.device)
        return torch.exp(-D / (2 * sigma**2))


@dataclass
class UnbiasedState:
    K0: torch.Tensor  # Gram with zeroed diagonal
    total: float  # 1^T K0 1
    rows: torch.Tensor  # K0 1
    hsic_self: float


class UnbiasedCKA(Metric):
    """Linear CKA with the unbiased HSIC estimator of Song et al. (2012)  (Groger et al. Eq. 22)."""

    name = "cka_unbiased"
    family = "spectral"

    def prepare(self, X) -> UnbiasedState:
        X = center(as_tensor(X, device=self.device))
        K0 = X @ X.T
        K0.fill_diagonal_(0.0)
        n = K0.shape[0]
        rows = K0.sum(1)
        total = float(rows.sum())
        tr = float((K0 * K0).sum())
        hs = self._hsic_terms(tr, total, total, float(rows @ rows), n)
        return UnbiasedState(K0=K0, total=total, rows=rows, hsic_self=hs)

    @staticmethod
    def _hsic_terms(tr_kl: float, sk: float, sl: float, kl1: float, n: int) -> float:
        return (tr_kl + sk * sl / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * kl1) / (n * (n - 3))

    def score(self, sx: UnbiasedState, sy: UnbiasedState, perm=None) -> float:
        n = sx.K0.shape[0]
        L0 = permute_square(sy.K0, perm)
        rl = sy.rows if perm is None else sy.rows[perm]
        hxy = self._hsic_terms(float((sx.K0 * L0).sum()), sx.total, sy.total, float(sx.rows @ rl), n)
        den = sx.hsic_self * sy.hsic_self
        return hxy / den**0.5 if den > 0 else 0.0


@dataclass
class BasisState:
    Q: torch.Tensor  # (n, p) orthonormal basis of the SVD-reduced, centred representation


class _CCABase(Metric):
    family = "spectral"

    def __init__(self, var_explained: float = 0.99, max_dim: Optional[int] = 200,
                 device: Optional[str] = None):
        super().__init__(device)
        self.var_explained = var_explained
        self.max_dim = max_dim

    def params(self):
        return {"var_explained": self.var_explained, "max_dim": self.max_dim}

    def prepare(self, X) -> BasisState:
        X = center(as_tensor(X, device=self.device))
        U, S, _ = torch.linalg.svd(X, full_matrices=False)
        var = S**2
        cum = torch.cumsum(var, 0) / var.sum().clamp_min(1e-12)
        p = int(torch.searchsorted(cum, torch.tensor(self.var_explained, device=cum.device)).item()) + 1
        p = min(p, U.shape[1])
        if self.max_dim is not None:
            p = min(p, self.max_dim)
        return BasisState(Q=U[:, :p].contiguous())

    def _cca(self, sx: BasisState, sy: BasisState, perm):
        Qy = sy.Q if perm is None else sy.Q[perm]
        M = sx.Q.T @ Qy
        U, rho, _ = torch.linalg.svd(M, full_matrices=False)
        return U, torch.clamp(rho, 0.0, 1.0)


class SVCCA(_CCABase):
    """Mean canonical correlation between the top-variance subspaces (Raghu et al. 2017)."""

    name = "svcca"

    def score(self, sx, sy, perm=None) -> float:
        _, rho = self._cca(sx, sy, perm)
        return rho.mean().item()


class PWCCA(_CCABase):
    """Projection-weighted CCA; weight_i = ||h_i^X||_1 over samples (Groger et al. Eq. 25-26)."""

    name = "pwcca"
    symmetric = False

    def score(self, sx, sy, perm=None) -> float:
        U, rho = self._cca(sx, sy, perm)
        h = sx.Q @ U  # canonical variables of X, (n, r)
        w = h.abs().sum(0)
        return float((w * rho).sum() / w.sum().clamp_min(1e-12))
