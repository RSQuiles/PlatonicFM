"""Geneformer V1 / V2 (Theodoris et al. 2023; Chen et al. 2024).  Env: envs/geneformer.yml

Tokenisation uses Geneformer's own TranscriptomeTokenizer (median-normalised rank-value
encoding of raw counts); the forward pass is ours so that every hidden layer is kept.

spec keys:
  checkpoint     path to a model folder of the HF repo ctheodoris/Geneformer,
                 e.g. Geneformer-V1-10M, Geneformer-V2-104M, Geneformer-V2-316M
  model_version  V1 | V2   (selects token dictionaries, input size 2048/4096, CLS/EOS tokens)
  pooling        mean (gene tokens only, default) | cls (V2 only)
  random_init    true -> same architecture, randomly initialised weights (control)
"""

from __future__ import annotations

import logging

import numpy as np

from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)


@register("geneformer")
class GeneformerAdapter(Adapter):
    def _tokenize(self, adata, dataset):
        from geneformer import TranscriptomeTokenizer
        import datasets as hfds

        work = self.workdir(dataset)
        src = work / "h5ad"
        src.mkdir(exist_ok=True)
        a = adata.copy()
        a.var["ensembl_id"] = a.var["ensembl_id"].astype(str).to_numpy()
        a.obs["n_counts"] = np.asarray(a.X.sum(1)).ravel()
        a.obs["cell_id"] = a.obs_names.astype(str)
        a.write_h5ad(src / "probe.h5ad")
        version = self.spec.get("model_version", "V2")
        tk = TranscriptomeTokenizer(custom_attr_name_dict={"cell_id": "cell_id"},
                                    nproc=int(self.spec.get("nproc", 4)), model_version=version)
        prefix = f"probe_{version}"
        tk.tokenize_data(str(src), str(work), prefix, file_format="h5ad")
        ds = hfds.load_from_disk(str(work / f"{prefix}.dataset"))
        pad_id = getattr(tk, "gene_token_dict", {}).get("<pad>", 0)
        return ds, pad_id, version

    def _model(self):
        import torch
        from transformers import BertConfig, BertForMaskedLM

        ckpt = str(self.checkpoint())
        if self.spec.get("random_init", False):
            torch.manual_seed(self.seed)
            model = BertForMaskedLM(BertConfig.from_pretrained(ckpt))
        else:
            model = BertForMaskedLM.from_pretrained(ckpt)
        return model.to(self.device).eval()

    def extract(self, adata, dataset: str) -> ExtractionResult:
        import torch

        adata, _ = self.prepare_input(adata)
        ds, pad_id, version = self._tokenize(adata, dataset)
        special = version != "V1"
        pooling = self.spec.get("pooling", "mean")
        if pooling == "cls" and not special:
            raise ValueError("cls pooling requires a V2 model")
        model = self._model()

        ids = list(ds["cell_id"])
        toks = list(ds["input_ids"])
        lengths = np.array([len(t) for t in toks])
        min_len = 3 if special else 1  # need at least one gene token
        keep = np.flatnonzero(lengths >= min_len)
        sort_idx = np.argsort(-lengths[keep], kind="stable")
        order = keep[sort_idx]  # length-sorted batches = less padding
        outs = {}
        with torch.no_grad():
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                L = int(lengths[b].max())
                inp = torch.full((len(b), L), pad_id, dtype=torch.long)
                for r, i in enumerate(b):
                    inp[r, : lengths[i]] = torch.tensor(toks[i])
                att = (torch.arange(L)[None, :] < torch.tensor(lengths[b])[:, None])
                inp, att = inp.to(self.device), att.to(self.device)
                hs = model(input_ids=inp, attention_mask=att.long(), output_hidden_states=True).hidden_states
                if pooling == "cls":
                    pooled = [h[:, 0] for h in hs]
                else:
                    valid = att.clone()
                    if special:  # drop <cls> (first) and <eos> (last valid) tokens
                        valid[:, 0] = False
                        last = torch.tensor(lengths[b] - 1, device=self.device)
                        valid[torch.arange(len(b), device=self.device), last] = False
                    w = valid.unsqueeze(-1).float()
                    pooled = [(h * w).sum(1) / w.sum(1).clamp_min(1) for h in hs]
                for l, p in enumerate(pooled):
                    outs.setdefault(l, []).append(p.float().cpu().numpy())
                if s // self.batch_size % 50 == 0:
                    log.info("geneformer: %d / %d cells", s + len(b), len(order))
        inv = np.argsort(sort_idx, kind="stable")  # undo length sort -> original order of `keep`
        layers = {l: np.concatenate(v)[inv] for l, v in outs.items()}
        cell_ids = [ids[i] for i in keep]
        return ExtractionResult(layers=layers, cell_ids=cell_ids, final_layer=max(layers), pooling=pooling,
                                extra={"model_version": version, "random_init": bool(self.spec.get("random_init"))})
