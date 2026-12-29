"""Run one adapter on one probe dataset and write the result to the embedding store."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Optional

from ..config import load_models, load_paths
from ..data import load_probe
from .adapters.base import get_adapter
from .store import EmbeddingStore

log = logging.getLogger(__name__)


def run_extraction(model: str, dataset: str, config_dir=None, device: str = "cuda",
                   overwrite: bool = False, paths: Optional[Dict[str, Path]] = None) -> Path:
    paths = paths or load_paths(config_dir)
    spec = load_models(config_dir)[model]
    store = EmbeddingStore(paths["embeddings"], dtype=spec.get("store_dtype", "float16"))
    if store.exists(dataset, model) and not overwrite:
        log.info("%s/%s already extracted; skipping", dataset, model)
        return store.path(dataset, model)
    adata = load_probe(paths, dataset)
    adapter = get_adapter(spec, paths, device=device)
    adapter.seed_everything()
    t0 = time.time()
    res = adapter.extract(adata, dataset)
    dropped = adata.n_obs - len(res.cell_ids)
    if dropped:
        log.warning("%s dropped %d / %d cells", model, dropped, adata.n_obs)
    extra = {
        "family": spec.get("family"), "n_params": spec.get("n_params"), "adapter": spec["adapter"],
        "regime": adata.uns.get("platonic_align", {}).get("regime"), "seconds": round(time.time() - t0, 1),
        "n_dropped": int(dropped), **res.extra,
    }
    return store.write(dataset, model, res.layers, res.cell_ids, final_layer=res.final_layer,
                       pooling=res.pooling, extra=extra)
