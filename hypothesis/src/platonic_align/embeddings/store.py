"""On-disk embedding store: the contract between extraction and analysis.

Layout::

    {root}/{dataset}/{model}/meta.json
    {root}/{dataset}/{model}/cells.txt           # one cell id per line, row order of every layer
    {root}/{dataset}/{model}/layer_{i:03d}.npy   # (n_cells, d_i), float16 by default

``meta.json`` records the layer indices present, their widths, which index is the
model's own (final) cell embedding, pooling, and model metadata from models.yaml.
Layer index convention: 0 = input embedding layer, 1..L = transformer blocks; an
adapter may add L+1 for a post-encoder head (e.g. UCE's decoder output).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np


@dataclass
class EmbeddingMeta:
    model: str
    dataset: str
    layers: List[int]
    dims: List[int]
    final_layer: int
    n_cells: int
    pooling: str = "unknown"
    extra: Dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return self.__dict__.copy()


class LayerAccumulator:
    """Collect per-batch pooled layer outputs, then hand a {layer: array} dict to the store."""

    def __init__(self):
        self._parts: Dict[int, List[np.ndarray]] = {}

    def add(self, layer: int, batch: np.ndarray) -> None:
        self._parts.setdefault(int(layer), []).append(np.asarray(batch, dtype=np.float32))

    def add_many(self, outputs: Dict[int, np.ndarray]) -> None:
        for layer, arr in outputs.items():
            self.add(layer, arr)

    def result(self) -> Dict[int, np.ndarray]:
        return {l: np.concatenate(p, axis=0) for l, p in sorted(self._parts.items())}


class EmbeddingStore:
    def __init__(self, root: Union[str, Path], dtype: str = "float16"):
        self.root = Path(root)
        self.dtype = dtype

    def path(self, dataset: str, model: str) -> Path:
        return self.root / dataset / model

    def exists(self, dataset: str, model: str) -> bool:
        return (self.path(dataset, model) / "meta.json").exists()

    def write(self, dataset: str, model: str, layers: Dict[int, np.ndarray], cell_ids: Sequence[str],
              final_layer: Optional[int] = None, pooling: str = "unknown", extra: Optional[dict] = None) -> Path:
        if not layers:
            raise ValueError("no layers to write")
        cell_ids = [str(c) for c in cell_ids]
        n = len(cell_ids)
        if len(set(cell_ids)) != n:
            raise ValueError("cell ids must be unique")
        d = self.path(dataset, model)
        d.mkdir(parents=True, exist_ok=True)
        idx = sorted(int(l) for l in layers)
        dims = []
        for l in idx:
            arr = np.asarray(layers[l])
            if arr.ndim != 2 or arr.shape[0] != n:
                raise ValueError(f"layer {l}: shape {arr.shape} incompatible with {n} cells")
            if not np.isfinite(arr).all():
                raise ValueError(f"layer {l}: non-finite values")
            np.save(d / f"layer_{l:03d}.npy", arr.astype(self.dtype))
            dims.append(int(arr.shape[1]))
        (d / "cells.txt").write_text("\n".join(cell_ids) + "\n")
        meta = EmbeddingMeta(model=model, dataset=dataset, layers=idx, dims=dims,
                             final_layer=idx[-1] if final_layer is None else int(final_layer),
                             n_cells=n, pooling=pooling,
                             extra={**(extra or {}), "written": time.strftime("%Y-%m-%d %H:%M:%S")})
        (d / "meta.json").write_text(json.dumps(meta.to_json(), indent=2))
        return d

    def meta(self, dataset: str, model: str) -> EmbeddingMeta:
        return EmbeddingMeta(**json.loads((self.path(dataset, model) / "meta.json").read_text()))

    def cell_ids(self, dataset: str, model: str) -> List[str]:
        return (self.path(dataset, model) / "cells.txt").read_text().split()

    def models(self, dataset: str) -> List[str]:
        d = self.root / dataset
        return sorted(p.name for p in d.iterdir() if (p / "meta.json").exists()) if d.exists() else []

    def resolve_layers(self, dataset: str, model: str, layers: Union[str, int, Iterable[int]] = "final") -> List[int]:
        """'final' | 'all' | 'stride:N' (always keeps the final layer) | int | list of ints. Negative ints index from the end."""
        meta = self.meta(dataset, model)
        avail = meta.layers
        if layers == "final":
            return [meta.final_layer]
        if layers == "all":
            return list(avail)
        if isinstance(layers, str) and layers.startswith("stride:"):
            s = int(layers.split(":")[1])
            sel = avail[::s]
            if meta.final_layer not in sel:
                sel = sel + [meta.final_layer]
            return sorted(set(sel))
        if isinstance(layers, int):
            layers = [layers]
        out = [avail[l] if l < 0 else l for l in layers]
        missing = [l for l in out if l not in avail]
        if missing:
            raise KeyError(f"{model}: layers {missing} not stored (available {avail})")
        return out

    def load(self, dataset: str, model: str, layer: int, cells: Optional[Sequence[str]] = None,
             mmap: bool = True) -> np.ndarray:
        arr = np.load(self.path(dataset, model) / f"layer_{int(layer):03d}.npy", mmap_mode="r" if mmap else None)
        if cells is not None:
            pos = {c: i for i, c in enumerate(self.cell_ids(dataset, model))}
            arr = arr[np.array([pos[c] for c in cells])]
        return np.asarray(arr, dtype=np.float32)


def common_cells(store: EmbeddingStore, dataset: str, models: Sequence[str]) -> List[str]:
    """Cells embedded by every model, in the first model's order (paired comparison requires identical rows)."""
    ids = store.cell_ids(dataset, models[0])
    keep = set(ids)
    for m in models[1:]:
        keep &= set(store.cell_ids(dataset, m))
    return [c for c in ids if c in keep]
