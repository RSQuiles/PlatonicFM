"""Permutation null-calibration of representational similarity (Groger et al., ICML 2026).

* Scalar calibration (Algorithm 1): compare s(X, Y) against K null scores
  s(X, Y[pi_k]); tau_alpha is the ceil((1-alpha)(K+1))-th order statistic of
  {s_obs} ∪ nulls; s_cal = max((s_obs - tau)/(s_max - tau), 0); add-one p-value.
* Aggregation-aware calibration (Algorithm 2): the SAME permutation is applied to all
  layers of model B; the null is the distribution of the reported aggregate
  (e.g. max over the layer grid), which removes the depth (look-elsewhere) confounder.

Null draws use each metric's prepared state, so a draw relabels rather than rebuilds.
Semantics match the reference implementation ``calibrated_similarity`` exactly when
given the same permutations (see tests/test_calibration.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Sequence, Union

import numpy as np
import torch

from .metrics.base import Metric, as_tensor

_EPS = 1e-12


@dataclass
class CalibratedScore:
    raw: float
    tau: float
    calibrated: float
    p_value: float
    K: int
    alpha: float
    null_mean: float
    null_std: float

    def to_dict(self) -> dict:
        return asdict(self)


def make_permutations(n: int, K: int, seed: int = 0, device=None) -> torch.Tensor:
    """K independent uniform permutations of range(n), shape (K, n). Generated on CPU for reproducibility."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    perms = torch.stack([torch.randperm(n, generator=g) for _ in range(K)])
    return perms.to(device) if device is not None else perms


def critical_value(obs: float, null: np.ndarray, alpha: float) -> float:
    K = len(null)
    combined = np.sort(np.concatenate([[obs], np.asarray(null, dtype=np.float64)]))
    idx = int(math.ceil((1.0 - alpha) * (K + 1))) - 1
    return float(combined[max(0, min(idx, K))])


def p_value(obs: float, null: np.ndarray) -> float:
    null = np.asarray(null)
    return float((1.0 + (null >= obs).sum()) / (len(null) + 1))


def calibrated_value(obs: float, tau: float, smax: Optional[float]) -> float:
    if smax is None:
        return max(obs - tau, 0.0)
    return float(np.clip((obs - tau) / max(smax - tau, _EPS), 0.0, 1.0))


def summarize(obs: float, null: np.ndarray, alpha: float, smax: Optional[float]) -> CalibratedScore:
    null = np.asarray(null, dtype=np.float64)
    tau = critical_value(obs, null, alpha)
    return CalibratedScore(
        raw=float(obs), tau=tau, calibrated=calibrated_value(obs, tau, smax), p_value=p_value(obs, null),
        K=len(null), alpha=alpha, null_mean=float(null.mean()), null_std=float(null.std()),
    )


def _perms_for(n: int, K: int, seed: int, perms: Optional[torch.Tensor], device) -> torch.Tensor:
    if perms is None:
        perms = make_permutations(n, K, seed)
    if perms.shape[1] != n:
        raise ValueError(f"permutations have length {perms.shape[1]}, expected n={n}")
    return perms.to(device) if device is not None else perms


@torch.no_grad()
def null_distribution(metric: Metric, sx, sy, perms: torch.Tensor) -> np.ndarray:
    return np.array([metric.score(sx, sy, p) for p in perms], dtype=np.float64)


@torch.no_grad()
def calibrate(metric: Metric, X, Y, *, K: int = 500, alpha: float = 0.05, seed: int = 0,
              perms: Optional[torch.Tensor] = None) -> CalibratedScore:
    """Scalar null-calibration (Algorithm 1) of ``metric`` between X and Y (row-aligned)."""
    sx, sy = metric.prepare(X), metric.prepare(Y)
    n = _num_rows(X)
    perms = _perms_for(n, K, seed, perms, metric.device)
    obs = metric.score(sx, sy)
    return summarize(obs, null_distribution(metric, sx, sy, perms), alpha, metric.smax)


@torch.no_grad()
def calibrate_function(sim: Callable, X, Y, *, K: int = 500, alpha: float = 0.05, seed: int = 0,
                       smax: Optional[float] = 1.0, perms: Optional[torch.Tensor] = None) -> CalibratedScore:
    """Brute-force calibration of an arbitrary ``sim(X, Y) -> float`` (rebuilds per draw)."""
    X, Y = as_tensor(X), as_tensor(Y)
    perms = _perms_for(X.shape[0], K, seed, perms, None)
    obs = float(sim(X, Y))
    null = np.array([float(sim(X, Y[p])) for p in perms])
    return summarize(obs, null, alpha, smax)


AggFn = Union[str, Callable[[np.ndarray], float]]


def _aggregate(S: np.ndarray, agg: AggFn) -> float:
    if callable(agg):
        return float(agg(S))
    if agg == "max":
        return float(S.max())
    if agg == "mean":
        return float(S.mean())
    if agg == "diag_max":  # best layer at matched relative depth
        return float(np.max(np.diagonal(S)))
    raise ValueError(f"unknown aggregator {agg!r}")


@dataclass
class LayerCalibration:
    aggregate: CalibratedScore
    agg: str
    S: np.ndarray  # observed (LA, LB) similarity grid
    S_calibrated: np.ndarray  # per-pair scalar-calibrated grid (descriptive only; not multiplicity-corrected)
    best_pair: tuple  # argmax of S (layer indices into the provided lists)
    layers_a: List[int] = field(default_factory=list)
    layers_b: List[int] = field(default_factory=list)


@torch.no_grad()
def calibrate_layers(metric: Metric, X_layers: Sequence, Y_layers: Sequence, *, agg: AggFn = "max",
                     K: int = 500, alpha: float = 0.05, seed: int = 0,
                     perms: Optional[torch.Tensor] = None,
                     layers_a: Optional[List[int]] = None, layers_b: Optional[List[int]] = None) -> LayerCalibration:
    """Aggregation-aware null-calibration (Algorithm 2).

    Equivalent to Algorithm 2's loop order (permutation outer, layers inner) because the
    same K permutations are reused for every layer pair; looping layers outermost keeps
    only one prepared X-layer state in memory at a time (Y states are cached).
    """
    n = _num_rows(X_layers[0])
    perms = _perms_for(n, K, seed, perms, metric.device)
    LA, LB = len(X_layers), len(Y_layers)
    sy_all = [metric.prepare(Y) for Y in Y_layers]
    S = np.zeros((LA, LB))
    N = np.zeros((perms.shape[0], LA, LB))
    for a, X in enumerate(X_layers):
        sx = metric.prepare(X)
        for b, sy in enumerate(sy_all):
            S[a, b] = metric.score(sx, sy)
            N[:, a, b] = null_distribution(metric, sx, sy, perms)
        del sx
    t_obs = _aggregate(S, agg)
    t_null = np.array([_aggregate(N[k], agg) for k in range(N.shape[0])])
    S_cal = np.zeros_like(S)
    for a in range(LA):
        for b in range(LB):
            tau = critical_value(S[a, b], N[:, a, b], alpha)
            S_cal[a, b] = calibrated_value(S[a, b], tau, metric.smax)
    best = np.unravel_index(int(np.argmax(S)), S.shape)
    return LayerCalibration(
        aggregate=summarize(t_obs, t_null, alpha, metric.smax), agg=agg if isinstance(agg, str) else "custom",
        S=S, S_calibrated=S_cal, best_pair=(int(best[0]), int(best[1])),
        layers_a=list(layers_a) if layers_a is not None else list(range(LA)),
        layers_b=list(layers_b) if layers_b is not None else list(range(LB)),
    )


def _num_rows(X) -> int:
    return int(X.shape[0])
