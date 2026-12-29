"""scGPT (Cui et al. 2024).  Env: envs/scgpt.yml

Mirrors ``scgpt.tasks.cell_emb.embed_data`` (vocab filtering, DataCollator with per-cell
binning, ``model._encode``) and adds forward hooks on every encoder layer.
Per-cell binning is rank-based, so raw counts give the same tokens as normalised data.

spec keys:
  checkpoint            folder with args.json, best_model.pt, vocab.json (e.g. scGPT_human)
  max_length            genes per cell (default 1200, as in embed_data)
  pooling               cls (default; scGPT's cell embedding) | mean (non-pad gene tokens)
  use_fast_transformer  true needs flash-attn (default false: PyTorch attention, weights remapped)
  random_init           true -> same architecture, random weights (control)
"""

from __future__ import annotations

import json
import logging

import numpy as np
import scipy.sparse as sp

from ._torch_utils import LayerCapture
from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)


@register("scgpt")
class ScGPTAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        import torch
        from scgpt.data_collator import DataCollator
        from scgpt.model import TransformerModel
        from scgpt.tokenizer import GeneVocab
        from scgpt.utils import load_pretrained

        adata, _ = self.prepare_input(adata)
        mdir = self.checkpoint()
        cfg = json.loads((mdir / "args.json").read_text())
        vocab = GeneVocab.from_file(mdir / "vocab.json")
        for t in ("<pad>", "<cls>", "<eoc>"):
            if t not in vocab:
                vocab.append_token(t)
        vocab.set_default_index(vocab["<pad>"])

        symbols = adata.var["gene_symbol"].astype(str).to_numpy()
        in_vocab = np.array([g in vocab for g in symbols])
        log.info("scgpt: %d / %d genes in vocabulary", in_vocab.sum(), len(symbols))
        a = adata[:, in_vocab]
        gene_ids = np.array(vocab(list(symbols[in_vocab])), dtype=int)
        counts = sp.csr_matrix(a.X)

        use_fast = bool(self.spec.get("use_fast_transformer", False))
        model = TransformerModel(
            ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
            nlayers=cfg["nlayers"], nlayers_cls=cfg.get("n_layers_cls", 3), n_cls=1, vocab=vocab,
            dropout=cfg.get("dropout", 0.2), pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
            do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
            explicit_zero_prob=False, use_fast_transformer=use_fast, fast_transformer_backend="flash",
            pre_norm=False,
        )
        if not self.spec.get("random_init", False):
            load_pretrained(model, torch.load(mdir / "best_model.pt", map_location="cpu"), verbose=False)
        model = model.to(self.device).eval()
        enc = model.transformer_encoder
        for attr in ("enable_nested_tensor", "use_nested_tensor"):  # keep hook outputs as padded tensors
            if hasattr(enc, attr):
                setattr(enc, attr, False)

        pad_id = vocab[cfg["pad_token"]]
        collator = DataCollator(do_padding=True, pad_token_id=pad_id, pad_value=cfg["pad_value"], do_mlm=False,
                                do_binning=True, max_length=int(self.spec.get("max_length", 1200)), sampling=True,
                                keep_first_n_tokens=1)
        cls_id = vocab["<cls>"]
        pooling = self.spec.get("pooling", "cls")
        blocks = {i + 1: layer for i, layer in enumerate(enc.layers)}
        outs, kept = {}, []
        amp = self.device.startswith("cuda")
        with torch.no_grad(), torch.autocast("cuda", enabled=amp), LayerCapture(blocks, pre={0: enc.layers[0]}) as cap:
            for s in range(0, a.n_obs, self.batch_size):
                items = []
                for i in range(s, min(s + self.batch_size, a.n_obs)):
                    row = counts.getrow(i)
                    nz, vals = row.indices, row.data
                    if len(nz) == 0:
                        continue
                    genes = np.insert(gene_ids[nz], 0, cls_id)
                    values = np.insert(vals.astype(np.float32), 0, cfg["pad_value"])
                    items.append({"id": i, "genes": torch.from_numpy(genes).long(),
                                  "expressions": torch.from_numpy(values).float()})
                    kept.append(i)
                if not items:
                    continue
                batch = collator(items)
                g = batch["gene"].to(self.device)
                pad_mask = g.eq(pad_id)
                model._encode(g, batch["expr"].to(self.device), src_key_padding_mask=pad_mask, batch_labels=None)
                for l, h in cap.pop().items():
                    if pooling == "cls":
                        p = h[:, 0]
                    else:
                        valid = ~pad_mask[:, : h.shape[1]]
                        valid[:, 0] = False
                        w = valid.unsqueeze(-1).to(h.dtype)
                        p = (h * w).sum(1) / w.sum(1).clamp_min(1)
                    outs.setdefault(l, []).append(p.float().cpu().numpy())
        layers = {l: np.concatenate(v) for l, v in outs.items()}
        return ExtractionResult(layers=layers, cell_ids=[str(a.obs_names[i]) for i in kept],
                                final_layer=max(layers), pooling=pooling,
                                extra={"n_genes_in_vocab": int(in_vocab.sum()),
                                       "random_init": bool(self.spec.get("random_init"))})
