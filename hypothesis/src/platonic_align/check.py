"""Pre-flight check: are all files a model x dataset extraction needs present on this machine?

Meant for offline compute clusters, where a missing file only shows up as a failed job
(or as an attempted download that hangs). Nothing is imported from the model packages;
only paths and conda env names are checked.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .data.prepare import probe_path

# path-valued spec keys; relative ones resolve against paths.checkpoints (as Adapter.checkpoint does),
# except `repo`, which is a code checkout (absolute or ~)
_CKPT_KEYS = ("checkpoint", "model_files")
ORTHOLOGS = "orthologs_mouse_human.tsv"


def _resolve(value: str, root: Path) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else root / p


def conda_envs() -> Optional[set]:
    """Names of the conda envs on this machine, or None when conda is not available."""
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "env", "list", "--json"], capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return {Path(p).name for p in json.loads(out.stdout).get("envs", [])} | {"base"}


def model_requirements(spec: Dict[str, Any], paths: Dict[str, Path]) -> Dict[str, Path]:
    req = {k: _resolve(spec[k], paths["checkpoints"]) for k in _CKPT_KEYS if spec.get(k)}
    if spec.get("repo"):
        req["repo"] = Path(str(spec["repo"])).expanduser()
    if spec.get("adapter") == "geneformer" and spec.get("checkpoint"):
        # the tokenizer package (pip install -e checkpoints/Geneformer) lives one level above the model folders
        req["geneformer_pkg"] = req["checkpoint"].parent / "geneformer"
    if spec.get("adapter") == "uce" and "model_files" in req:
        mf = req.pop("model_files")
        for f in ("species_chrom.csv", "species_offsets.pkl", "all_tokens.torch", "protein_embeddings"):
            req[f"uce:{f}"] = mf / f
        if "checkpoint" not in req:
            req["checkpoint"] = mf / "4layer_model.torch"
    return req


def run_check(models: Dict[str, Dict[str, Any]], datasets: Dict[str, Dict[str, Any]],
              paths: Dict[str, Path], envs: Optional[set] = None) -> List[Dict[str, Any]]:
    """One row per missing-or-present requirement: {scope, item, path, ok}."""
    rows = []
    for d, spec in datasets.items():
        rows.append({"scope": d, "item": "probe", "path": probe_path(paths, d), "ok": probe_path(paths, d).exists()})
    mouse_sets = [d for d, s in datasets.items() if s.get("species", "human") == "mouse"]
    needs_orthologs = any("mouse" not in m.get("species", ["human"]) and "human" in m.get("species", ["human"])
                          for m in models.values())
    if mouse_sets and needs_orthologs:
        p = paths["raw"] / ORTHOLOGS
        rows.append({"scope": "data", "item": "orthologs", "path": p, "ok": p.exists()})
    for name, spec in models.items():
        for item, p in model_requirements(spec, paths).items():
            rows.append({"scope": name, "item": item, "path": p, "ok": p.exists()})
        if envs is not None and spec.get("env"):
            rows.append({"scope": name, "item": "env", "path": spec["env"], "ok": spec["env"] in envs})
    return rows
