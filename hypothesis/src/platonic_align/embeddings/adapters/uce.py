"""UCE - Universal Cell Embeddings (Rosen et al. 2023).  Env: envs/uce.yml

Runs UCE's own ``eval_single_anndata.py`` in-process (all argument handling, gene
filtering, protein-embedding tokens and sentence sampling stay upstream). Before the
script runs, ``model.TransformerModel.__init__`` is patched to attach hooks that record
the CLS token (position 0; the encoder is sequence-first) of:
  0      positional-encoder output (input to block 1)
  1..L   every TransformerEncoderLayer
  L+1    UCE's own embedding: decoder(output)[0], L2-normalised (equals obsm['X_uce'])
Row order is checked against obsm['X_uce'] of the script's output file.

spec keys:
  repo         cloned snap-stanford/UCE
  model_files  folder with species_chrom.csv, species_offsets.pkl, all_tokens.torch, 4layer_model.torch and
               protein_embeddings/ (scripts/fetch_assets.sh). Without it UCE downloads them from figshare into
               <repo>/model_files on first use, which fails on offline compute nodes.
  checkpoint   model weights (default: <model_files>/4layer_model.torch); 33 layers: 33l_8ep_1024t_1280.torch
  nlayers      4 | 33

Offline: UCE also reads ``./model_files/protein_embeddings`` relative to the repo regardless of
--protein_embeddings_dir (data_proc/gene_embeddings.py), so the contents of ``model_files`` are
symlinked into ``<repo>/model_files/`` (the repo's own new_species_protein_embeddings.csv stays).
"""

_MODEL_FILES = ("species_chrom.csv", "species_offsets.pkl", "all_tokens.torch", "protein_embeddings")

from __future__ import annotations

import logging
import os
import runpy
import sys
from pathlib import Path

import numpy as np

from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)

_SPECIES = {"human": "human", "mouse": "mouse"}


@register("uce")
class UCEAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        import anndata as ad
        import torch

        adata, species = self.prepare_input(adata)
        repo = Path(self.spec["repo"]).expanduser().resolve()
        work = self.workdir(dataset)
        name = "probe"
        a = adata.copy()
        a.var_names = a.var["gene_symbol"].astype(str).to_numpy()  # UCE expects gene symbols
        a.var_names_make_unique()
        a.write_h5ad(work / f"{name}.h5ad")
        for f in work.glob(f"{name}_*"):  # stale intermediates would be reused (--skip)
            f.unlink()

        mf = self._model_files(repo)
        ckpt = str(self.checkpoint()) if self.spec.get("checkpoint") else str(mf / "4layer_model.torch")
        if not Path(ckpt).exists():
            raise FileNotFoundError(f"UCE weights {ckpt} missing (run scripts/fetch_assets.sh uce)")
        nlayers = int(self.spec.get("nlayers", 4))

        sys.path.insert(0, str(repo))
        import model as uce_model  # noqa: E402  (UCE repo)

        captured = {"layers": {}, "emb": []}
        orig_init = uce_model.TransformerModel.__init__
        orig_fwd = uce_model.TransformerModel.forward

        def _cls_hook(idx):
            def fn(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured["layers"].setdefault(idx, []).append(t[0].detach().float().cpu().numpy())
            return fn

        def patched_init(self_, *args, **kw):
            orig_init(self_, *args, **kw)
            self_.pos_encoder.register_forward_hook(_cls_hook(0))
            for i, layer in enumerate(self_.transformer_encoder.layers):
                layer.register_forward_hook(_cls_hook(i + 1))

        def patched_forward(self_, src, mask):
            gene_output, embedding = orig_fwd(self_, src, mask)
            captured["emb"].append(embedding.detach().float().cpu().numpy())
            return gene_output, embedding

        uce_model.TransformerModel.__init__ = patched_init
        uce_model.TransformerModel.forward = patched_forward
        argv, cwd = sys.argv, os.getcwd()
        try:
            os.chdir(repo)  # the script resolves ./model_files/... relative to the cwd
            sys.argv = ["eval_single_anndata.py", "--adata_path", str(work / f"{name}.h5ad"),
                        "--dir", str(work) + os.sep, "--species", _SPECIES[species], "--model_loc", ckpt,
                        "--nlayers", str(nlayers), "--batch_size", str(self.batch_size),
                        "--spec_chrom_csv_path", str(mf / "species_chrom.csv"),
                        "--token_file", str(mf / "all_tokens.torch"),
                        "--protein_embeddings_dir", str(mf / "protein_embeddings") + os.sep,
                        "--offset_pkl_path", str(mf / "species_offsets.pkl")]
            with torch.no_grad():
                runpy.run_path(str(repo / "eval_single_anndata.py"), run_name="__main__")
        finally:
            sys.argv = argv
            os.chdir(cwd)
            uce_model.TransformerModel.__init__ = orig_init
            uce_model.TransformerModel.forward = orig_fwd

        out = ad.read_h5ad(work / f"{name}_uce_adata.h5ad")
        final = np.asarray(out.obsm["X_uce"], dtype=np.float32)
        emb = np.concatenate(captured["emb"])
        if emb.shape != final.shape or not np.allclose(emb, final, atol=1e-3):
            raise RuntimeError("UCE hook order does not match obsm['X_uce']; refusing to write misaligned layers")
        layers = {l: np.concatenate(v) for l, v in sorted(captured["layers"].items())}
        layers[nlayers + 1] = final
        # map symbols back to probe cell ids (obs_names are preserved by UCE)
        return ExtractionResult(layers=layers, cell_ids=[str(c) for c in out.obs_names], final_layer=nlayers + 1,
                                pooling="cls", extra={"nlayers": nlayers, "species": species})

    def _model_files(self, repo: Path) -> Path:
        """Folder holding UCE's auxiliary files; linked into <repo>/model_files so relative reads work offline."""
        if not self.spec.get("model_files"):
            return repo / "model_files"
        mf = self.checkpoint("model_files").resolve()
        missing = [f for f in _MODEL_FILES if not (mf / f).exists()]
        if missing:
            raise FileNotFoundError(f"UCE model_files {mf} lacks {missing} (run scripts/fetch_assets.sh uce)")
        target = repo / "model_files"
        target.mkdir(exist_ok=True)
        for f in _MODEL_FILES + ("4layer_model.torch",):
            src, dst = mf / f, target / f
            if src.exists() and not (dst.exists() or dst.is_symlink()):
                dst.symlink_to(src, target_is_directory=src.is_dir())
        return mf
