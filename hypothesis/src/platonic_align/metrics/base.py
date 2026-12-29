"""Metric protocol.

Every metric separates an expensive, permutation-invariant ``prepare`` step (kNN
graph, centred Gram matrix, RDM ranks, orthonormal basis, ...) from a cheap
``score`` step that accepts an optional row permutation of Y. This is what makes
permutation null-calibration affordable (Groger et al. 2026, App. D): a null draw
``s(X, Y[perm])`` only relabels the prepared structure of Y instead of rebuilding it.

Convention: ``score(sx, sy, perm)`` equals ``metric(X, Y[perm])``, i.e. row ``i``
of the permuted Y is original row ``perm[i]``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import torch


def as_tensor(X, device=None, dtype=torch.float32) -> torch.Tensor:
    if isinstance(X, torch.Tensor):
        return X.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(X), dtype=dtype, device=device)


def center(X: torch.Tensor) -> torch.Tensor:
    return X - X.mean(dim=0, keepdim=True)


def center_gram(K: torch.Tensor) -> torch.Tensor:
    """H K H with H = I - 11^T/n, without materialising H."""
    row = K.mean(dim=1, keepdim=True)
    col = K.mean(dim=0, keepdim=True)
    return K - row - col + K.mean()


def permute_square(M: torch.Tensor, perm: Optional[torch.Tensor]) -> torch.Tensor:
    """M'[i, j] = M[perm[i], perm[j]] (Gram/RDM of the row-permuted representation)."""
    if perm is None:
        return M
    return M[perm][:, perm]


class Metric(ABC):
    """Base class for representational similarity metrics."""

    name: str = "metric"
    family: str = "unknown"  # neighborhood | spectral | geometric
    smax: Optional[float] = 1.0  # known maximum; None = unbounded
    symmetric: bool = True
    #: True if ``score`` with a permutation is much cheaper than rebuilding.
    fast_permutation: bool = True

    def __init__(self, device: Optional[str] = None):
        self.device = device

    @abstractmethod
    def prepare(self, X) -> Any:
        """Build the permutation-invariant state for one representation."""

    @abstractmethod
    def score(self, sx: Any, sy: Any, perm: Optional[torch.Tensor] = None) -> float:
        """Similarity between prepared X and prepared Y (rows of Y permuted by ``perm``)."""

    def __call__(self, X, Y) -> float:
        return self.score(self.prepare(X), self.prepare(Y))

    def params(self) -> dict:
        return {}

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params().items())
        return f"{type(self).__name__}({p})"
