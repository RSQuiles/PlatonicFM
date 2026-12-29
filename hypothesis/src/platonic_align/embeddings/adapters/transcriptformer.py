"""TranscriptFormer (Pearce et al. 2025).  Env: envs/transcriptformer.yml

Uses the documented CLI (``transcriptformer inference``); cell embeddings come from
obsm['embeddings']. Per-layer embeddings use ``--embedding-layer-index``: one
inference pass per requested layer, so keep ``layers`` short (e.g. [-1] or a few
indices). -1 (the last layer) is stored as the final layer.

spec keys:
  checkpoint  folder from `transcriptformer download tf-sapiens|tf-exemplar|tf-metazoa`
              (e.g. checkpoints/tf_sapiens)
  layers      list of layer indices for --embedding-layer-index (default [-1])
  precision   16-mixed (default) | 32
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)


@register("transcriptformer")
class TranscriptFormerAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        import anndata as ad

        adata, species = self.prepare_input(adata)
        work = self.workdir(dataset)
        a = adata.copy()
        a.var["ensembl_id"] = a.var["ensembl_id"].astype(str).to_numpy()
        a.raw = None  # make the CLI read raw counts from X
        inp = work / "probe.h5ad"
        a.write_h5ad(inp)

        requested = [int(l) for l in self.spec.get("layers", [-1])]
        layers, ids = {}, None
        for li in requested:
            fname = f"emb_layer{li}.h5ad"
            cmd = ["transcriptformer", "inference", "--checkpoint-path", str(self.checkpoint()),
                   "--data-file", str(inp), "--output-path", str(work), "--output-filename", fname,
                   "--batch-size", str(self.batch_size), "--gene-col-name", "ensembl_id",
                   "--emb-type", "cell", "--precision", str(self.spec.get("precision", "16-mixed")),
                   "--embedding-layer-index", str(li)]
            log.info("running %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
            out = ad.read_h5ad(work / fname)
            if ids is None:
                ids = [str(c) for c in out.obs_names]
            elif ids != [str(c) for c in out.obs_names]:
                raise RuntimeError("TranscriptFormer cell order differs between layer runs")
            layers[li] = np.asarray(out.obsm["embeddings"], dtype=np.float32)
        # store negative indices as positions after the non-negative ones, -1 last (= final)
        pos = sorted(l for l in layers if l >= 0)
        neg = sorted(l for l in layers if l < 0)
        base = (max(pos) + 1) if pos else 0
        remap = {l: l for l in pos}
        remap.update({l: base + i for i, l in enumerate(neg)})
        stored = {remap[l]: v for l, v in layers.items()}
        final = remap[-1] if -1 in remap else max(stored)
        return ExtractionResult(layers=stored, cell_ids=ids, final_layer=final, pooling="cell(mean)",
                                extra={"embedding_layer_index": {str(remap[l]): l for l in layers},
                                       "species": species})
