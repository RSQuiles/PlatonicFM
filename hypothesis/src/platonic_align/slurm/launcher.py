"""Render and submit SLURM jobs for embedding extraction and per-dataset analysis.

Job settings come from configs/slurm.yaml; any model may override them with a
``slurm:`` mapping in models.yaml (e.g. more memory/time for UCE-33L).
Memory is ``mem_per_cpu`` (x cpus) unless ``mem`` is given; an override's own key wins.
CPU-only jobs (gpus: 0) use ``cpu_partition`` (null = cluster default) instead of ``partition``.

Extraction grouping (``group``):
  pair   one job per (model, dataset)                        job name pfm_<model>__<dataset>
  model  one job per model, its datasets in sequence          job name pfm_<model>
  all    one job, every model x dataset in sequence           job name pfm_extract_all
``local=True`` renders the ``all`` script (job name pfm_extract_local) and runs it with bash in the
current shell instead of sbatch, e.g. inside an interactive GPU allocation.
Every (model, dataset) step inside a job is wrapped the same way: a START/END banner with
timestamps, step index and duration in the job log, the step's own output also written to
slurm/logs/steps/<job>_<jobid>/<model>__<dataset>.log, and a summary table at the end.
A failed step does not stop the job; the job exits non-zero if any step failed.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import PKG_ROOT, config_path, load_yaml

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("templates") / "job.sbatch"
GROUPS = ("pair", "model", "all")


def _settings(config_dir, override: Optional[dict] = None) -> dict:
    p = config_path("slurm.yaml", config_dir)
    base = load_yaml(p) if p.exists() else {}
    return {**base, **(override or {})}


def _log_dir(s: dict) -> Path:
    d = Path(s.get("log_dir", "slurm/logs"))
    return d if d.is_absolute() else PKG_ROOT / d


def _uses_total_mem(s: dict, override: Optional[dict]) -> bool:
    ov = override or {}
    if "mem_per_cpu" in ov or "mem" in ov:  # the override's own memory key wins over the defaults
        return "mem_per_cpu" not in ov
    return not s.get("mem_per_cpu")


def render(job_name: str, env: str, command: str, config_dir=None, override: Optional[dict] = None) -> str:
    s = _settings(config_dir, override)
    log_dir = _log_dir(s)
    log_dir.mkdir(parents=True, exist_ok=True)
    opt = lambda flag, key: f"#SBATCH --{flag}={s[key]}" if s.get(key) else ""  # noqa: E731
    gpus = s.get("gpus", 1)
    gpu_line = ""
    if gpus:
        gpu_line = f"#SBATCH --gres=gpu:{s['gpu_type']}:{gpus}" if s.get("gpu_type") else f"#SBATCH --gres=gpu:{gpus}"
    partition_line = opt("partition", "partition" if gpus else "cpu_partition")
    if _uses_total_mem(s, override):
        mem_line = f"#SBATCH --mem={s.get('mem', '64G')}"
    else:
        mem_line = f"#SBATCH --mem-per-cpu={s['mem_per_cpu']}"
    return Template(TEMPLATE.read_text()).substitute(
        job_name=job_name, log_dir=str(log_dir), time=s.get("time", "04:00:00"), cpus=s.get("cpus", 8),
        mem_line=mem_line, gpu_line=gpu_line, partition_line=partition_line,
        account_line=opt("account", "account"), qos_line=opt("qos", "qos"),
        extra_sbatch="\n".join(f"#SBATCH {x}" for x in s.get("extra_sbatch", [])),
        env_setup=s.get("env_setup", "source \"$(conda info --base)/etc/profile.d/conda.sh\""),
        activate=s.get("activate", "conda activate {env}").format(env=env),
        extra_lines="\n".join(s.get("extra_lines", [])), project_dir=str(PKG_ROOT), command=command,
    )


def submit_script(text: str, path: Path, dry_run: bool = False, local: bool = False) -> Optional[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    if dry_run:
        log.info("wrote %s (dry run)", path)
        return None
    if local:  # run here; #SBATCH lines are plain comments to bash. Raises CalledProcessError on failure.
        log.info("running %s locally", path)
        subprocess.run(["bash", str(path)], check=True, env={**os.environ, "SLURM_JOB_NAME": path.stem})
        return None
    out = subprocess.run(["sbatch", str(path)], check=True, capture_output=True, text=True).stdout.strip()
    log.info("%s -> %s", path.name, out)
    return out


# --------------------------------------------------------------------------- resource arithmetic
def parse_time(t: str) -> int:
    """SLURM time ([D-]HH:MM:SS, HH:MM, or minutes) -> seconds."""
    t = str(t).strip()
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(x) for x in t.split(":")]
    if len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, sec = parts[0], parts[1], 0
    else:
        h, m, sec = parts[-3:]
    return ((days * 24 + h) * 60 + m) * 60 + sec


def format_time(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    d, h = divmod(h, 24)
    return f"{d}-{h:02d}:{m:02d}:{s:02d}" if d else f"{h:02d}:{m:02d}:{s:02d}"


def parse_mem(m: str) -> int:
    """'48G' / '96000M' / '1T' -> MB."""
    x = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)B?\s*", str(m).upper())
    if not x:
        raise ValueError(f"cannot parse memory {m!r}")
    return int(float(x.group(1)) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 ** 2}[x.group(2)])


def _job_override(spec: dict) -> dict:
    ov = dict(spec.get("slurm", {}))
    if not spec.get("gpu", True):
        ov["gpus"] = 0
    return ov


def _total_mem_mb(s: dict, override: dict) -> int:
    if _uses_total_mem(s, override):
        return parse_mem(s.get("mem", "64G"))
    return parse_mem(s["mem_per_cpu"]) * int(s.get("cpus", 8))


def merged_override(specs: Sequence[dict], n_steps: Sequence[int], config_dir=None,
                    time: Optional[str] = None) -> dict:
    """Resources for a job running several models in sequence: the largest memory / cpus / gpus of any
    model, and the sum of the per-step time limits (capped by ``max_time``) unless ``time`` is given."""
    base = _settings(config_dir)
    resolved = [(_settings(config_dir, _job_override(sp)), _job_override(sp)) for sp in specs]
    cpus = max(int(s.get("cpus", 8)) for s, _ in resolved)
    gpus = max(int(s.get("gpus", 1) or 0) for s, _ in resolved)
    mem_mb = max(_total_mem_mb(s, ov) for s, ov in resolved)
    ov: Dict = {"cpus": cpus, "gpus": gpus}
    # keep the cluster's memory style: per-CPU if the defaults use it
    if base.get("mem_per_cpu") and not base.get("mem"):
        ov["mem_per_cpu"] = f"{-(-mem_mb // cpus)}M"
    else:
        ov["mem"] = f"{mem_mb}M"
    if time:
        ov["time"] = time
    else:
        total = sum(parse_time(s.get("time", "04:00:00")) * n for (s, _), n in zip(resolved, n_steps))
        cap = base.get("max_time")
        ov["time"] = format_time(min(total, parse_time(cap)) if cap else total)
    return ov


# --------------------------------------------------------------------------- extraction jobs
_STEP_HELPERS = r'''# ---- step wrapper: banner, per-step log, status ------------------------------------
STEP_LOG_DIR="$step_root/$${SLURM_JOB_NAME:-local}_$${SLURM_JOB_ID:-$$$$}"
mkdir -p "$$STEP_LOG_DIR"
PFM_TOTAL=$n_steps; PFM_I=0; PFM_FAILED=0; PFM_SUMMARY=()
pfm_activate() {  # pfm_activate <env>; returns non-zero if the env cannot be activated
  set +u; $activate_fn; local rc=$$?; set -u; return $$rc
}
pfm_step() {  # pfm_step <model> <dataset> <env> <command...>
  local model="$$1" ds="$$2" env="$$3"; shift 3
  PFM_I=$$((PFM_I + 1))
  local tag="[$$PFM_I/$$PFM_TOTAL] $$model / $$ds" slog="$$STEP_LOG_DIR/$${model}__$${ds}.log" t0=$$SECONDS rc
  echo
  echo "=================================================================================="
  echo "[$$(date '+%F %T')] START $$tag   env=$$env"
  echo "    step log: $$slog"
  echo "=================================================================================="
  if [ "$${CONDA_DEFAULT_ENV:-}" != "$$env" ] && ! pfm_activate "$$env"; then
    rc=99; echo "cannot activate conda env $$env" | tee "$$slog"
  else
    set +e; "$$@" 2>&1 | tee "$$slog"; rc=$${PIPESTATUS[0]}; set -e
  fi
  local dt=$$((SECONDS - t0)) st=OK
  [ "$$rc" -eq 0 ] || { st="FAILED(rc=$$rc)"; PFM_FAILED=$$((PFM_FAILED + 1)); }
  echo "[$$(date '+%F %T')] END   $$tag   $$st   $$((dt / 60))m$$((dt % 60))s"
  PFM_SUMMARY+=("$$(printf '%-14s %-32s %-22s %6ss' "$$st" "$$model" "$$ds" "$$dt")")
}
pfm_summary() {
  echo
  echo "================================ summary ($$PFM_TOTAL steps, $$PFM_FAILED failed) ================================"
  printf '%s\n' "$${PFM_SUMMARY[@]}"
  echo "step logs: $$STEP_LOG_DIR"
  [ "$$PFM_FAILED" -eq 0 ]
}
'''


def _extract_cmd(name: str, ds: str, spec: dict, cfg_flag: str, overwrite: bool) -> str:
    return (f"platonic-align{cfg_flag} extract --model {shlex.quote(name)} --dataset {shlex.quote(ds)}"
            f" --device {'cuda' if spec.get('gpu', True) else 'cpu'}" + (" --overwrite" if overwrite else ""))


def _wrap_steps(steps: List[Tuple[str, str, str, str]], s: dict) -> str:
    """Bash body running (label, dataset, env, command) steps through the pfm_step wrapper + summary."""
    activate_fn = s.get("activate", "conda activate {env}").format(env='"$1"')
    head = Template(_STEP_HELPERS).substitute(step_root=str(_log_dir(s) / "steps"), n_steps=len(steps),
                                              activate_fn=activate_fn)
    body = [f"pfm_step {shlex.quote(label)} {shlex.quote(ds)} {shlex.quote(env)} {cmd}" for label, ds, env, cmd in steps]
    return head + "\n".join(body) + "\npfm_summary\n"


def _steps_script(steps: List[Tuple[str, str, dict]], config_dir, overwrite: bool, s: dict) -> str:
    cfg_flag = f" --config-dir {shlex.quote(str(config_dir))}" if config_dir else ""
    return _wrap_steps([(name, ds, spec.get("env", "platonic_align"), _extract_cmd(name, ds, spec, cfg_flag, overwrite))
                        for name, ds, spec in steps], s)


def plan_extractions(models: Dict[str, dict], datasets: List[str], group: str = "pair",
                     pairs: Optional[Sequence[Tuple[str, str]]] = None) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """[(job_name, [(model, dataset), ...]), ...] for the chosen grouping. ``pairs`` restricts the work
    (e.g. to those not yet extracted); default = every model x dataset."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}")
    todo = list(pairs) if pairs is not None else [(m, d) for m in models for d in datasets]
    if group == "pair":
        return [(f"pfm_{m}__{d}", [(m, d)]) for m, d in todo]
    if group == "model":
        out = []
        for m in models:
            mine = [(mm, d) for mm, d in todo if mm == m]
            if mine:
                out.append((f"pfm_{m}", mine))
        return out
    return [("pfm_extract_all", todo)] if todo else []


def submit_extractions(models: Dict[str, dict], datasets: List[str], config_dir=None, dry_run: bool = False,
                       overwrite: bool = False, group: str = "pair",
                       pairs: Optional[Sequence[Tuple[str, str]]] = None, time: Optional[str] = None,
                       local: bool = False) -> List[Path]:
    paths = []
    plan = plan_extractions(models, datasets, "all" if local else group, pairs)
    if local:
        plan = [("pfm_extract_local", steps) for _, steps in plan]
        time = None
    for job, steps in plan:
        names = list(dict.fromkeys(m for m, _ in steps))
        if len(steps) == 1:
            override = {**_job_override(models[names[0]]), **({"time": time} if time else {})}
        else:  # several steps in one job: largest resources, summed time limits
            override = merged_override([models[m] for m in names],
                                       [sum(1 for mm, _ in steps if mm == m) for m in names], config_dir, time)
        s = _settings(config_dir, override)
        # multi-model jobs start in the analysis env; each step then activates its model's env
        first_env = models[names[0]].get("env", "platonic_align") if len(names) == 1 else "platonic_align"
        cmd = _steps_script([(m, d, models[m]) for m, d in steps], config_dir, overwrite, s)
        text = render(job, first_env, cmd, config_dir, override)
        p = PKG_ROOT / "slurm" / "jobs" / f"{job}.sbatch"
        log.info("%s: %d step(s): %s", job, len(steps), ", ".join(f"{m}/{d}" for m, d in steps))
        submit_script(text, p, dry_run, local=local)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- analysis jobs
ANALYSIS_GROUPS = ("dataset", "all")


def _analysis_cmd(ds: str, cfg_flag: str, mflag: str) -> str:
    """One dataset's evaluate -> align -> extras -> plot, stopping at the first failing sub-step."""
    lines = ["set -eo pipefail"]
    for step in ("evaluate", "align", "extras", "plot"):
        flag = mflag if step != "plot" else ""
        lines.append(f'echo; echo "[$(date \'+%F %T\')] ----- {step} ({ds}) -----"')
        lines.append(f"platonic-align{cfg_flag} {step} --dataset {shlex.quote(ds)}{flag}")
    return "bash -c " + shlex.quote("\n".join(lines))


def submit_analysis(datasets: List[str], env: str = "platonic_align", config_dir=None, dry_run: bool = False,
                    models: Optional[Sequence[str]] = None, group: str = "dataset",
                    time: Optional[str] = None) -> List[Path]:
    """group=dataset: one job per dataset (pfm_analysis__<dataset>); group=all: one job running the datasets in
    sequence (pfm_analysis_all; time = per-dataset limit x datasets, capped at max_time, unless ``time``).
    Each dataset is one wrapped step (banner, step log, summary); a failing dataset does not stop the others."""
    if group not in ANALYSIS_GROUPS:
        raise ValueError(f"group must be one of {ANALYSIS_GROUPS}, got {group!r}")
    cfg_flag = f" --config-dir {shlex.quote(str(config_dir))}" if config_dir else ""
    mflag = f" --models {shlex.quote(','.join(models))}" if models else ""
    base = _settings(config_dir)
    ana = dict(base.get("analysis", {}))
    jobs = [(f"pfm_analysis__{ds}", [ds]) for ds in datasets] if group == "dataset" else [("pfm_analysis_all", list(datasets))]
    paths = []
    for job, dss in jobs:
        override = dict(ana)
        if time:
            override["time"] = time
        elif len(dss) > 1:
            total = parse_time(_settings(config_dir, ana).get("time", "04:00:00")) * len(dss)
            cap = base.get("max_time")
            override["time"] = format_time(min(total, parse_time(cap)) if cap else total)
        s = _settings(config_dir, override)
        cmd = _wrap_steps([("analysis", ds, env, _analysis_cmd(ds, cfg_flag, mflag)) for ds in dss], s)
        p = PKG_ROOT / "slurm" / "jobs" / f"{job}.sbatch"
        log.info("%s: datasets %s", job, ", ".join(dss))
        submit_script(render(job, env, cmd, config_dir, override), p, dry_run)
        paths.append(p)
    return paths


def submit_umap(datasets: List[str], env: str = "platonic_align", config_dir=None, dry_run: bool = False,
                models: Optional[Sequence[str]] = None, layer: str = "final") -> Path:
    """One job (CPU by default, see `umap:` in slurm.yaml) running `platonic-align umap` per dataset."""
    cfg_flag = f" --config-dir {shlex.quote(str(config_dir))}" if config_dir else ""
    mflag = f" --models {shlex.quote(','.join(models))}" if models else ""
    lines = []
    for ds in datasets:
        lines.append(f'echo; echo "[$(date \'+%F %T\')] ===== umap ({ds}) ====="')
        lines.append(f"platonic-align{cfg_flag} umap --dataset {shlex.quote(ds)}{mflag} --layer {shlex.quote(str(layer))}")
    override = {"gpus": 0, "time": "02:00:00", **_settings(config_dir).get("umap", {})}
    p = PKG_ROOT / "slurm" / "jobs" / "pfm_umap.sbatch"
    submit_script(render("pfm_umap", env, "\n".join(lines), config_dir, override), p, dry_run)
    return p
