"""TranscriptFormer (Pearce et al. 2025).  Env: envs/transcriptformer.yml

Uses the documented CLI (``transcriptformer inference``), which returns only the final-layer,
mean-pooled cell embedding (obsm['embeddings']); it has no layer selection, so a single
layer (0 = final) is stored. Intermediate layers would need forward hooks through the
Python API (not implemented).

The CLI rebuilds the output obs from the input columns and drops the cell names, so the
probe's cell ids travel in an obs column (``pfm_cell_id``) and are read back from it.

spec keys:
  checkpoint  folder from `transcriptformer download tf-sapiens|tf-exemplar|tf-metazoa`
              (e.g. transcriptformer/tf_sapiens)
  precision   16-mixed (default) | 32
"""

from __future__ import annotations

import logging
import subprocess

import numpy as np

from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)
ID_COL = "pfm_cell_id"


@register("transcriptformer")
class TranscriptFormerAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        import anndata as ad

        requested = self.spec.get("layers")
        if requested is not None and [int(l) for l in requested] != [-1]:
            raise ValueError(f"{self.spec.get('name')}: layers={requested} not supported; the TranscriptFormer CLI "
                             "only exposes the final cell embedding (remove `layers` from models.yaml)")

        adata, species = self.prepare_input(adata)
        work = self.workdir(dataset)
        a = adata.copy()
        a.var["ensembl_id"] = a.var["ensembl_id"].astype(str).to_numpy()
        a.obs[ID_COL] = a.obs_names.astype(str).to_numpy()
        a.raw = None  # make the CLI read raw counts from X
        inp = work / "probe.h5ad"
        a.write_h5ad(inp)

        fname = "emb_final.h5ad"
        cmd = ["transcriptformer", "inference", "--checkpoint-path", str(self.checkpoint()),
               "--data-file", str(inp), "--output-path", str(work), "--output-filename", fname,
               "--batch-size", str(self.batch_size), "--gene-col-name", "ensembl_id",
               "--emb-type", "cell", "--precision", str(self.spec.get("precision", "16-mixed"))]
        log.info("running %s", " ".join(cmd))
        subprocess.run(cmd, check=True)

        out = ad.read_h5ad(work / fname)
        ids = [str(c) for c in (out.obs[ID_COL] if ID_COL in out.obs else out.obs_names)]
        unknown = set(ids) - set(a.obs_names.astype(str))
        if unknown:
            raise RuntimeError(f"TranscriptFormer returned {len(unknown)} cell ids not in the probe "
                               f"(e.g. {sorted(unknown)[:3]}); cannot align embeddings to cells")
        emb = np.asarray(out.obsm["embeddings"], dtype=np.float32)
        if emb.shape[0] != len(ids):
            raise RuntimeError(f"TranscriptFormer: {emb.shape[0]} embeddings for {len(ids)} cells")
        return ExtractionResult(layers={0: emb}, cell_ids=ids, final_layer=0, pooling="cell(mean)",
                                extra={"species": species, "layer": "final (CLI exposes no other layers)"})
