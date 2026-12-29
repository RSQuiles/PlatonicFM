"""Adapter interface: one subclass per model family, registered by key.

An adapter turns the standard probe AnnData (raw counts, Ensembl var_names) into
pooled per-layer cell embeddings. Heavy model dependencies must be imported inside
methods, never at module level, so that the registry works in any environment.
"""

from __future__ import annotations

import importlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

_REGISTRY: Dict[str, type] = {}

# adapter key -> module that registers it (imported lazily)
_MODULES = {
    "baselines": "platonic_align.embeddings.adapters.baselines",
    "geneformer": "platonic_align.embeddings.adapters.geneformer",
    "scgpt": "platonic_align.embeddings.adapters.scgpt",
    "scfoundation": "platonic_align.embeddings.adapters.scfoundation",
    "uce": "platonic_align.embeddings.adapters.uce",
    "transcriptformer": "platonic_align.embeddings.adapters.transcriptformer",
}


def register(key: str):
    def deco(cls):
        _REGISTRY[key] = cls
        cls.key = key
        return cls
    return deco


def get_adapter(spec: Dict[str, Any], paths: Dict[str, Path], device: str = "cuda") -> "Adapter":
    key = spec["adapter"]
    if key not in _REGISTRY:
        if key not in _MODULES:
            raise KeyError(f"unknown adapter {key!r}; available: {sorted(_MODULES)}")
        importlib.import_module(_MODULES[key])
    return _REGISTRY[key](spec, paths, device)


@dataclass
class ExtractionResult:
    layers: Dict[int, np.ndarray]
    cell_ids: List[str]
    final_layer: int
    pooling: str
    extra: Dict[str, Any] = field(default_factory=dict)


class Adapter(ABC):
    key: str = "base"

    def __init__(self, spec: Dict[str, Any], paths: Dict[str, Path], device: str = "cuda"):
        self.spec = spec
        self.paths = paths
        self.device = device
        self.batch_size = int(spec.get("batch_size", 16))
        self.seed = int(spec.get("seed", 0))

    # ---- helpers -----------------------------------------------------------
    @property
    def species(self) -> List[str]:
        return list(self.spec.get("species", ["human"]))

    def prepare_input(self, adata):
        """Map to human orthologs when the probe species is not natively supported."""
        sp_ = adata.uns.get("platonic_align", {}).get("species", "human")
        if sp_ in self.species:
            return adata, sp_
        if sp_ == "mouse" and "human" in self.species:
            from ...data.orthologs import load_orthologs, map_to_human

            table = load_orthologs(self.paths["raw"] / "orthologs_mouse_human.tsv")
            return map_to_human(adata, table), "human"
        raise ValueError(f"{self.spec['name']} supports {self.species}, probe species is {sp_!r}")

    def checkpoint(self, key: str = "checkpoint") -> Path:
        p = Path(str(self.spec[key])).expanduser()
        return p if p.is_absolute() else self.paths["checkpoints"] / p

    def workdir(self, dataset: str) -> Path:
        d = self.paths["work"] / self.spec["name"] / dataset
        d.mkdir(parents=True, exist_ok=True)
        return d

    def seed_everything(self):
        import random

        random.seed(self.seed)
        np.random.seed(self.seed)
        try:
            import torch

            torch.manual_seed(self.seed)
        except ImportError:
            pass

    # ---- interface ----------------------------------------------------------
    @abstractmethod
    def extract(self, adata, dataset: str) -> ExtractionResult:
        """Embed every cell of ``adata`` (cells may be dropped; report the ids actually embedded)."""
