"""Geometric metrics (Groger et al. 2026, App. B.2.2): RSA and orthogonal Procrustes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .base import Metric, as_tensor, center, permute_square


@dataclass
class RSAState:
    Z: torch.Tensor  # symmetric n x n matrix of standardised RDM ranks (zero diagonal)


class RSA(Metric):
    """Spearman correlation between the strict upper triangles of the two RDMs.

    The ranks of the upper-triangle entries are standardised once; because a row
    permutation maps unordered pairs bijectively onto unordered pairs, the mean and
    norm of the rank vector are permutation-invariant and a null draw reduces to
    0.5 * sum(Z_X * Z_Y[perm][:, perm]).
    """

    name = "rsa"
    family = "geometric"

    def __init__(self, dissimilarity: str = "correlation", device: Optional[str] = None):
        super().__init__(device)
        self.dissimilarity = dissimilarity

    def params(self):
        return {"dissimilarity": self.dissimilarity}

    def _rdm(self, X: torch.Tensor) -> torch.Tensor:
        if self.dissimilarity == "correlation":
            Z = X - X.mean(1, keepdim=True)
            Z = torch.nn.functional.normalize(Z, dim=1)
            return 1.0 - Z @ Z.T
        if self.dissimilarity == "cosine":
            Z = torch.nn.functional.normalize(X, dim=1)
            return 1.0 - Z @ Z.T
        if self.dissimilarity == "euclidean":
            return torch.cdist(X, X)
        raise ValueError(f"unknown dissimilarity {self.dissimilarity!r}")

    def prepare(self, X) -> RSAState:
        X = as_tensor(X, device=self.device)
        D = self._rdm(X)
        n = D.shape[0]
        iu = torch.triu_indices(n, n, offset=1, device=D.device)
        v = D[iu[0], iu[1]]
        ranks = torch.empty_like(v)
        ranks[v.argsort()] = torch.arange(v.numel(), device=v.device, dtype=v.dtype)
        ranks = ranks - ranks.mean()
        ranks = ranks / torch.linalg.norm(ranks).clamp_min(1e-12)
        Z = torch.zeros((n, n), device=D.device, dtype=v.dtype)
        Z[iu[0], iu[1]] = ranks
        Z = Z + Z.T
        return RSAState(Z=Z)

    def score(self, sx: RSAState, sy: RSAState, perm=None) -> float:
        return 0.5 * float((sx.Z * permute_square(sy.Z, perm)).sum())


@dataclass
class ProcrustesState:
    T: torch.Tensor  # (n, r) principal scores of the centred, unit-Frobenius representation


class Procrustes(Metric):
    """Orthogonal Procrustes similarity s = 1 - d_Proc / ||Y_c||_F (Williams et al. 2021).

    Both representations are centred and scaled to unit Frobenius norm (otherwise the
    score depends on arbitrary activation scale). Different widths are handled by
    implicit zero-padding: d^2 = ||X||^2 + ||Y||^2 - 2 ||X^T Y||_*. The nuclear norm is
    computed from principal scores, which leaves it unchanged and keeps null draws cheap.
    ``max_dim`` optionally truncates the scores (approximation, for speed).
    """

    name = "procrustes"
    family = "geometric"

    def __init__(self, max_dim: Optional[int] = None, device: Optional[str] = None):
        super().__init__(device)
        self.max_dim = max_dim

    def params(self):
        return {"max_dim": self.max_dim}

    def prepare(self, X) -> ProcrustesState:
        X = center(as_tensor(X, device=self.device))
        X = X / torch.linalg.norm(X).clamp_min(1e-12)
        U, S, _ = torch.linalg.svd(X, full_matrices=False)
        r = U.shape[1] if self.max_dim is None else min(self.max_dim, U.shape[1])
        return ProcrustesState(T=(U[:, :r] * S[:r]).contiguous())

    def score(self, sx: ProcrustesState, sy: ProcrustesState, perm=None) -> float:
        Ty = sy.T if perm is None else sy.T[perm]
        nuc = torch.linalg.svdvals(sx.T.T @ Ty).sum()
        d = torch.sqrt(torch.clamp(2.0 - 2.0 * nuc, min=0.0))
        return float(1.0 - d)
