"""Render and submit one SLURM job per (model, dataset) extraction, or per-dataset analysis jobs.

Job settings come from configs/slurm.yaml; any model may override them with a
``slurm:`` mapping in models.yaml (e.g. more memory/time for UCE-33L).
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from pathlib import Path
from string import Template
from typing import Dict, List, Optional

from ..config import PKG_ROOT, config_path, load_yaml

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("templates") / "job.sbatch"


def _settings(config_dir, override: Optional[dict] = None) -> dict:
    p = config_path("slurm.yaml", config_dir)
    base = load_yaml(p) if p.exists() else {}
    return {**base, **(override or {})}


def render(job_name: str, env: str, command: str, config_dir=None, override: Optional[dict] = None) -> str:
    s = _settings(config_dir, override)
    log_dir = Path(s.get("log_dir", "slurm/logs"))
    log_dir = log_dir if log_dir.is_absolute() else PKG_ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    opt = lambda flag, key: f"#SBATCH --{flag}={s[key]}" if s.get(key) else ""  # noqa: E731
    gpus = s.get("gpus", 1)
    gpu_line = ""
    if gpus:
        gpu_line = f"#SBATCH --gres=gpu:{s['gpu_type']}:{gpus}" if s.get("gpu_type") else f"#SBATCH --gres=gpu:{gpus}"
    return Template(TEMPLATE.read_text()).substitute(
        job_name=job_name, log_dir=str(log_dir), time=s.get("time", "04:00:00"), cpus=s.get("cpus", 8),
        mem=s.get("mem", "64G"), gpu_line=gpu_line, partition_line=opt("partition", "partition"),
        account_line=opt("account", "account"), qos_line=opt("qos", "qos"),
        extra_sbatch="\n".join(f"#SBATCH {x}" for x in s.get("extra_sbatch", [])),
        env_setup=s.get("env_setup", "source \"$(conda info --base)/etc/profile.d/conda.sh\""),
        activate=s.get("activate", "conda activate {env}").format(env=env),
        extra_lines="\n".join(s.get("extra_lines", [])), project_dir=str(PKG_ROOT), command=command,
    )


def submit_script(text: str, path: Path, dry_run: bool = False) -> Optional[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    if dry_run:
        log.info("wrote %s (dry run)", path)
        return None
    out = subprocess.run(["sbatch", str(path)], check=True, capture_output=True, text=True).stdout.strip()
    log.info("%s -> %s", path.name, out)
    return out


def submit_extractions(models: Dict[str, dict], datasets: List[str], config_dir=None, dry_run: bool = False,
                       overwrite: bool = False) -> List[Path]:
    paths = []
    cfg_flag = f" --config-dir {shlex.quote(str(config_dir))}" if config_dir else ""
    for name, spec in models.items():
        for ds in datasets:
            job = f"pfm_{name}__{ds}"
            cmd = (f"platonic-align{cfg_flag} extract --model {shlex.quote(name)} --dataset {shlex.quote(ds)}"
                   f" --device {'cuda' if spec.get('gpu', True) else 'cpu'}" + (" --overwrite" if overwrite else ""))
            override = dict(spec.get("slurm", {}))
            if not spec.get("gpu", True):
                override["gpus"] = 0
            text = render(job, spec.get("env", "platonic_align"), cmd, config_dir, override)
            p = PKG_ROOT / "slurm" / "jobs" / f"{job}.sbatch"
            submit_script(text, p, dry_run)
            paths.append(p)
    return paths


def submit_analysis(datasets: List[str], env: str = "platonic_align", config_dir=None, dry_run: bool = False) -> List[Path]:
    paths = []
    cfg_flag = f" --config-dir {shlex.quote(str(config_dir))}" if config_dir else ""
    for ds in datasets:
        job = f"pfm_analysis__{ds}"
        cmd = "\n".join(f"platonic-align{cfg_flag} {step} --dataset {shlex.quote(ds)}"
                        for step in ("evaluate", "align", "extras", "plot"))
        p = PKG_ROOT / "slurm" / "jobs" / f"{job}.sbatch"
        submit_script(render(job, env, cmd, config_dir, _settings(config_dir).get("analysis", {})), p, dry_run)
        paths.append(p)
    return paths
