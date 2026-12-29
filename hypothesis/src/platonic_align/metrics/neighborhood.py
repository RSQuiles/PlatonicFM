"""Neighborhood metrics: mutual kNN, cycle-kNN, CKNNA (Huh et al. 2024; Groger et al. 2026 App. B.2.3).

All three are computed from the k-nearest-neighbour index sets (plus, for CKNNA, the
linear-kernel values on those edges). Nothing of size n x n is ever materialised:

* a permutation of Y's rows relabels its kNN graph: N_{Y[perm]}(i) = inv[N_Y(perm[i])],
* set intersections are done with an (n, k, k) equality tensor,
* CKNNA's centred Frobenius inner product <H P H, H Q H> is expanded into
  <P, Q> - (cs_P.cs_Q + rs_P.rs_Q)/n + sum(P) sum(Q)/n^2, where P, Q are supported on
  kNN edges only (cs/rs = column/row sums).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .base import Metric, as_tensor, center


@dataclass
class KNNState:
    idx: torch.Tensor  # (n, k) neighbour indices, self excluded
    kval: torch.Tensor  # (n, k) linear-kernel values <x_i, x_j> on those edges
    n: int
    self_norm: Optional[float] = None  # ||H (M ⊙ K) H||_F, for CKNNA


def _features(X, normalize: bool, do_center: bool, device) -> torch.Tensor:
    X = as_tensor(X, device=device)
    if do_center:
        X = center(X)
    if normalize:
        X = torch.nn.functional.normalize(X, dim=1)
    return X


def knn_graph(X: torch.Tensor, k: int, distance: str = "cosine", chunk: int = 2048):
    """Indices and inner-product values of the k nearest neighbours of every row (self excluded).

    ``X`` must already be preprocessed (normalised for ``cosine``).
    """
    n = X.shape[0]
    if k >= n:
        raise ValueError(f"k={k} must be < n={n}")
    sqn = (X * X).sum(1) if distance == "euclidean" else None
    idx_out, val_out = [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ip = X[s:e] @ X.T  # (c, n)
        if distance == "cosine" or distance == "ip":
            score = ip.clone()
        elif distance == "euclidean":
            score = -(sqn[s:e, None] - 2 * ip + sqn[None, :])
        else:
            raise ValueError(f"unknown distance {distance!r}")
        rows = torch.arange(e - s, device=X.device)
        score[rows, rows + s] = float("-inf")
        idx = score.topk(k, dim=1).indices
        idx_out.append(idx)
        val_out.append(ip.gather(1, idx))
    return torch.cat(idx_out), torch.cat(val_out)


def permute_knn(state: KNNState, perm: Optional[torch.Tensor]):
    """kNN indices / kernel values of the row-permuted representation Y[perm]."""
    if perm is None:
        return state.idx, state.kval
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    return inv[state.idx[perm]], state.kval[perm]


class _KNNMetric(Metric):
    family = "neighborhood"

    def __init__(self, k: int = 10, distance: str = "cosine", normalize: bool = True,
                 center: bool = False, device: Optional[str] = None):
        super().__init__(device)
        self.k = int(k)
        self.distance = distance
        self.normalize = normalize
        self.center = center

    def params(self):
        return {"k": self.k, "distance": self.distance}

    def prepare(self, X) -> KNNState:
        F = _features(X, self.normalize, self.center, self.device)
        idx, kval = knn_graph(F, self.k, self.distance)
        return KNNState(idx=idx, kval=kval, n=F.shape[0])


class MutualKNN(_KNNMetric):
    """mKNN_k(X, Y) = mean_i |N_X(i) ∩ N_Y(i)| / k   (null expectation k/(n-1))."""

    name = "mknn"

    def score(self, sx: KNNState, sy: KNNState, perm=None) -> float:
        ny, _ = permute_knn(sy, perm)
        eq = sx.idx[:, :, None] == ny[:, None, :]
        return (eq.any(2).sum(1).float() / self.k).mean().item()


class CycleKNN(_KNNMetric):
    """cycle-kNN_k(X, Y) = mean_i 1[i ∈ ∪_{j ∈ N_Y(i)} N_X(j)]   (Groger et al. Eq. 35)."""

    name = "cycle_knn"
    symmetric = False

    def score(self, sx: KNNState, sy: KNNState, perm=None) -> float:
        ny, _ = permute_knn(sy, perm)
        n = sx.n
        back = sx.idx[ny]  # (n, k, k): N_X(j) for every j in N_Y(i)
        anchor = torch.arange(n, device=back.device)[:, None, None]
        return (back == anchor).flatten(1).any(1).float().mean().item()


class CKNNA(_KNNMetric):
    """CKA restricted to mutual kNN edges (Huh et al. 2024; Groger et al. Eq. 36).

    CKNNA = <H(A⊙K_X)H, H(A⊙K_Y)H>_F / (||H(M_X⊙K_X)H||_F ||H(M_Y⊙K_Y)H||_F),
    with linear kernels on the (normalised) features and A = M_X ⊙ M_Y.
    """

    name = "cknna"

    @staticmethod
    def _self_norm(idx: torch.Tensor, kval: torch.Tensor, n: int) -> float:
        rs = kval.sum(1)
        cs = torch.zeros(n, device=kval.device, dtype=kval.dtype).index_add_(0, idx.flatten(), kval.flatten())
        tot = kval.sum()
        sq = (kval * kval).sum() - (cs @ cs + rs @ rs) / n + tot * tot / n**2
        return float(torch.sqrt(torch.clamp(sq, min=0.0)))

    def prepare(self, X) -> KNNState:
        st = super().prepare(X)
        st.self_norm = self._self_norm(st.idx, st.kval, st.n)
        return st

    def score(self, sx: KNNState, sy: KNNState, perm=None) -> float:
        ny, ky = permute_knn(sy, perm)
        n = sx.n
        eq = (sx.idx[:, :, None] == ny[:, None, :]).to(sx.kval.dtype)  # mutual edges
        p = sx.kval * eq.sum(2)  # (n, kx): K_X on mutual edges, else 0
        q = ky * eq.sum(1)  # (n, ky): K_Y on mutual edges, else 0
        pq = torch.einsum("ia,iab,ib->", sx.kval, eq, ky)
        rs_p, rs_q = p.sum(1), q.sum(1)
        cs_p = torch.zeros(n, device=p.device, dtype=p.dtype).index_add_(0, sx.idx.flatten(), p.flatten())
        cs_q = torch.zeros(n, device=q.device, dtype=q.dtype).index_add_(0, ny.flatten(), q.flatten())
        num = pq - (cs_p @ cs_q + rs_p @ rs_q) / n + p.sum() * q.sum() / n**2
        den = sx.self_norm * sy.self_norm
        return float(num / den) if den > 0 else 0.0
