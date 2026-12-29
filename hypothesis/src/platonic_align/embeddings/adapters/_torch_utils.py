"""Hook-based capture of per-layer hidden states and pooling helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence

import torch


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    raise TypeError(f"cannot find tensor in hook output of type {type(out)}")


class LayerCapture:
    """Register forward hooks on ``modules`` (index -> module); store each output per forward pass.

    ``pre`` modules are captured from their *input* (forward_pre_hook), used for the
    embedding-layer output that enters the first block.
    """

    def __init__(self, modules: Dict[int, torch.nn.Module], pre: Optional[Dict[int, torch.nn.Module]] = None):
        self.modules = modules
        self.pre = pre or {}
        self.outputs: Dict[int, torch.Tensor] = {}
        self._handles = []

    def _hook(self, idx):
        def fn(_m, _inp, out):
            t = _first_tensor(out)
            if getattr(t, "is_nested", False):
                t = t.to_padded_tensor(0.0)
            self.outputs[idx] = t.detach()
        return fn

    def _pre_hook(self, idx):
        def fn(_m, inp):
            t = _first_tensor(inp)
            self.outputs[idx] = t.detach()
        return fn

    def __enter__(self):
        for i, m in self.modules.items():
            self._handles.append(m.register_forward_hook(self._hook(i)))
        for i, m in self.pre.items():
            self._handles.append(m.register_forward_pre_hook(self._pre_hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def pop(self) -> Dict[int, torch.Tensor]:
        out, self.outputs = self.outputs, {}
        return dict(sorted(out.items()))


def masked_mean(h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over the sequence axis of (B, S, D) using a (B, S) boolean mask of valid tokens."""
    w = valid.to(h.dtype).unsqueeze(-1)
    return (h * w).sum(1) / w.sum(1).clamp_min(1.0)


def find_block_list(model: torch.nn.Module, min_len: int = 2) -> torch.nn.ModuleList:
    """The longest nn.ModuleList in ``model`` (heuristic for its stack of transformer blocks)."""
    best = None
    for _name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) >= min_len:
            if best is None or len(m) > len(best):
                best = m
    if best is None:
        raise RuntimeError("no ModuleList of transformer blocks found")
    return best


def to_numpy_f32(t: torch.Tensor):
    return t.float().cpu().numpy()
