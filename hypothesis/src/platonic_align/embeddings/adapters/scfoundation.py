"""scFoundation (Hao et al. 2024).  Env: envs/scfoundation.yml

Replicates ``model/get_embedding.py`` (input_type=singlecell, output_type=cell,
pre_normalized=F) in batches, with hooks on every encoder block:

  x = log1p(counts / total * 1e4) over the 19,264-gene panel, plus two depth tokens
  [T, S] chosen by ``tgthighres`` (f<k>: log10(total*k), a<k>: log10(total)+k, t<k>: k), S = log10(total)
  -> gatherData keeps non-zero tokens -> token_emb + pos_emb -> encoder.
Cell embedding (pool 'all') = concat[T token, S token, max over genes, mean over genes].
Because gatherData pads at the end of each row, the T/S tokens sit at positions
n_valid-1 / n_valid-2 per row, not at -1/-2 of the padded batch (the reference script uses batch size 1).

spec keys:
  repo        path to the cloned scFoundation repository (its model/ dir is put on sys.path)
  checkpoint  models.ckpt (cell embedding checkpoint, key='cell')
  gene_index  OS_scRNA_gene_index.19264.tsv (default: <repo>/model/OS_scRNA_gene_index.19264.tsv)
  tgthighres  default 't4' (get_embedding.py default)
  pool        all (default, 4 x 768 dims) | mean
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._torch_utils import LayerCapture, find_block_list
from .base import Adapter, ExtractionResult, register

log = logging.getLogger(__name__)


def _depth_tokens(total: np.ndarray, tgthighres: str) -> np.ndarray:
    k = float(tgthighres[1:])
    s = np.log10(total)
    if tgthighres[0] == "f":
        t = np.log10(total * k)
    elif tgthighres[0] == "a":
        t = s + k
    elif tgthighres[0] == "t":
        t = np.full_like(s, k)
    else:
        raise ValueError("tgthighres must start with f, a or t")
    return np.stack([t, s], axis=1)


@register("scfoundation")
class ScFoundationAdapter(Adapter):
    def extract(self, adata, dataset: str) -> ExtractionResult:
        import torch

        adata, _ = self.prepare_input(adata)
        repo = Path(self.spec["repo"]).expanduser()
        sys.path.insert(0, str(repo / "model"))
        from load import gatherData, load_model_frommmf  # noqa: E402  (scFoundation repo)

        gene_index = Path(self.spec.get("gene_index", repo / "model" / "OS_scRNA_gene_index.19264.tsv"))
        panel = pd.read_csv(gene_index, header=0, delimiter="\t")["gene_name"].tolist()
        sym = adata.var["gene_symbol"].astype(str).to_numpy()
        col = {g: i for i, g in enumerate(panel)}
        src = np.array([i for i, g in enumerate(sym) if g in col])
        _, first = np.unique(sym[src], return_index=True)  # first occurrence of duplicated symbols
        src = src[np.sort(first)]
        dst = np.array([col[g] for g in sym[src]])
        log.info("scfoundation: %d / %d panel genes present", len(dst), len(panel))
        X = sp.csr_matrix(adata.X, dtype=np.float32)[:, src]
        M = sp.csr_matrix((np.ones(len(src)), (np.arange(len(src)), dst)), shape=(len(src), len(panel)))
        X = (X @ M).tocsr()  # cells x 19264 panel, zero-filled

        model, cfg = load_model_frommmf(str(self.checkpoint()), key="cell")
        model = model.to(self.device).eval()
        pad_id = cfg["pad_token_id"]
        blocks = find_block_list(model.encoder)
        hooks = {i + 1: b for i, b in enumerate(blocks)}
        tgt = self.spec.get("tgthighres", "t4")
        pool = self.spec.get("pool", "all")
        G = len(panel)
        total = np.asarray(X.sum(1)).ravel()
        keep = np.flatnonzero(total > 1)  # S = log10(total) must be > 0 to survive gatherData
        outs = {}
        with torch.no_grad(), LayerCapture(hooks, pre={0: blocks[0]}) as cap:
            for s in range(0, len(keep), self.batch_size):
                b = keep[s:s + self.batch_size]
                dense = X[b].toarray()
                norm = np.log1p(dense / total[b, None] * 1e4)
                x = np.concatenate([norm, _depth_tokens(total[b], tgt)], axis=1)
                x = torch.tensor(x, dtype=torch.float32, device=self.device)
                gene_ids = torch.arange(G + 2, device=self.device).repeat(len(b), 1)
                labels = x > 0
                xg, xpad = gatherData(x, labels, pad_id)
                pos, _ = gatherData(gene_ids, labels, pad_id)
                h = model.token_emb(torch.unsqueeze(xg, 2).float(), output_weight=0) + model.pos_emb(pos)
                final = model.encoder(h, xpad)
                n_valid = labels.sum(1)
                captured = cap.pop()
                captured[len(blocks) + 1] = final  # post-norm encoder output = the model's own embedding
                rows = torch.arange(len(b), device=self.device)
                pos_idx = torch.arange(xg.shape[1], device=self.device)[None, :]
                gene_mask = pos_idx < (n_valid - 2)[:, None]
                for l, hl in captured.items():
                    w = gene_mask.unsqueeze(-1).to(hl.dtype)
                    mean = (hl * w).sum(1) / w.sum(1).clamp_min(1)
                    if pool == "mean":
                        p = mean
                    else:
                        mx = hl.masked_fill(~gene_mask.unsqueeze(-1), float("-inf")).max(1).values
                        p = torch.cat([hl[rows, n_valid - 1], hl[rows, n_valid - 2], mx, mean], dim=1)
                    outs.setdefault(l, []).append(p.float().cpu().numpy())
                if s // self.batch_size % 100 == 0:
                    log.info("scfoundation: %d / %d cells", s + len(b), len(keep))
        layers = {l: np.concatenate(v) for l, v in sorted(outs.items())}
        return ExtractionResult(layers=layers, cell_ids=[str(adata.obs_names[i]) for i in keep],
                                final_layer=max(layers), pooling=f"{pool}/{tgt}",
                                extra={"n_panel_genes_present": int(len(dst)),
                                       "note": f"layers 1..{len(blocks)} are pre-final-norm block outputs; "
                                               f"{len(blocks) + 1} is the normalised encoder output"})
