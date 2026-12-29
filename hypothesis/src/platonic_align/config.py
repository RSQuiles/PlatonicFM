"""YAML config loading (models.yaml, datasets.yaml, analysis.yaml, slurm.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]  # hypothesis/
DEFAULT_CONFIG_DIR = PKG_ROOT / "configs"


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def config_path(name: str, config_dir: Optional[Union[str, Path]] = None) -> Path:
    return Path(config_dir or DEFAULT_CONFIG_DIR) / name


def load_models(config_dir=None) -> Dict[str, Dict[str, Any]]:
    cfg = load_yaml(config_path("models.yaml", config_dir))
    defaults = cfg.get("defaults", {})
    return {name: {**defaults, **spec, "name": name} for name, spec in cfg["models"].items()}


def load_datasets(config_dir=None) -> Dict[str, Dict[str, Any]]:
    cfg = load_yaml(config_path("datasets.yaml", config_dir))
    return {name: {**spec, "name": name} for name, spec in cfg["datasets"].items()}


def load_paths(config_dir=None) -> Dict[str, Path]:
    """Data/embedding/result roots from configs/paths.yaml (relative paths resolve against the project root)."""
    p = config_path("paths.yaml", config_dir)
    cfg = load_yaml(p) if p.exists() else {}
    out = {}
    for key, default in (("probes", "data/probes"), ("raw", "data/raw"), ("embeddings", "embeddings"),
                         ("results", "results"), ("checkpoints", "checkpoints"), ("work", "work")):
        v = Path(cfg.get(key, default)).expanduser()
        out[key] = v if v.is_absolute() else PKG_ROOT / v
    return out
