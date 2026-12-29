"""Representational similarity metrics with fast permutation support.

Use :func:`get_metric` to build a metric from a name and keyword parameters, e.g.
``get_metric("mknn", k=10)``.
"""

from __future__ import annotations

from typing import Dict, Type

from .base import Metric
from .geometric import RSA, Procrustes
from .neighborhood import CKNNA, CycleKNN, MutualKNN
from .spectral import PWCCA, SVCCA, LinearCKA, RBFCKA, UnbiasedCKA

METRICS: Dict[str, Type[Metric]] = {
    cls.name: cls
    for cls in (MutualKNN, CycleKNN, CKNNA, LinearCKA, RBFCKA, UnbiasedCKA, SVCCA, PWCCA, RSA, Procrustes)
}


def get_metric(name: str, device=None, **params) -> Metric:
    try:
        cls = METRICS[name]
    except KeyError:
        raise KeyError(f"unknown metric {name!r}; available: {sorted(METRICS)}") from None
    return cls(device=device, **params)


def metric_label(m: Metric) -> str:
    """Stable label used in result tables, e.g. 'mknn[k=10]'."""
    p = m.params()
    if not p:
        return m.name
    return m.name + "[" + ",".join(f"{k}={v}" for k, v in p.items()) + "]"


__all__ = ["Metric", "METRICS", "get_metric", "metric_label"] + [c.__name__ for c in METRICS.values()]
