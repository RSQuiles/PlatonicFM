"""End-to-end smoke test on CPU: synthetic probe -> baseline 'models' -> evaluate -> align -> plot."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from platonic_align.cli import app
from platonic_align.config import DEFAULT_CONFIG_DIR
from platonic_align.embeddings.store import EmbeddingStore, common_cells
from platonic_align.slurm.launcher import render


@pytest.fixture()
def cfg_dir(tmp_path):
    d = tmp_path / "configs"
    shutil.copytree(DEFAULT_CONFIG_DIR, d)
    paths = {k: str(tmp_path / k) for k in ("probes", "raw", "embeddings", "results", "checkpoints", "work")}
    (d / "paths.yaml").write_text(yaml.safe_dump(paths))
    ana = yaml.safe_load((d / "analysis.yaml").read_text())
    ana.update(device="cpu", K=49)
    (d / "analysis.yaml").write_text(yaml.safe_dump(ana))
    ds = yaml.safe_load((d / "datasets.yaml").read_text())
    ds["datasets"]["synthetic_1k"]["n_cells"] = 400
    (d / "datasets.yaml").write_text(yaml.safe_dump(ds))
    return d


def _run(cfg_dir, *args):
    r = CliRunner().invoke(app, ["--config-dir", str(cfg_dir), *args], catch_exceptions=False)
    assert r.exit_code == 0, r.output
    return r.output


def test_store_roundtrip(tmp_path):
    s = EmbeddingStore(tmp_path)
    layers = {0: np.random.rand(5, 3), 2: np.random.rand(5, 4)}
    s.write("ds", "m", layers, [f"c{i}" for i in range(5)], pooling="mean")
    s.write("ds", "m2", {0: np.random.rand(3, 2)}, ["c4", "c1", "c0"])
    assert s.meta("ds", "m").layers == [0, 2] and s.meta("ds", "m").final_layer == 2
    assert s.resolve_layers("ds", "m", "all") == [0, 2]
    assert s.resolve_layers("ds", "m", -1) == [2]
    cells = common_cells(s, "ds", ["m", "m2"])
    assert cells == ["c0", "c1", "c4"]
    np.testing.assert_allclose(s.load("ds", "m", 2, cells=["c4"]), layers[2][[4]], atol=1e-3)


def test_end_to_end(cfg_dir, tmp_path):
    _run(cfg_dir, "prepare-data", "--dataset", "synthetic_1k")
    for m in ("pca50", "hvg2000", "random-proj512"):
        _run(cfg_dir, "extract", "--model", m, "--dataset", "synthetic_1k", "--device", "cpu")
    out = _run(cfg_dir, "list")
    assert "pca50" in out
    _run(cfg_dir, "evaluate", "--dataset", "synthetic_1k")
    _run(cfg_dir, "align", "--dataset", "synthetic_1k")
    _run(cfg_dir, "extras", "--dataset", "synthetic_1k")
    _run(cfg_dir, "plot", "--dataset", "synthetic_1k")
    out = _run(cfg_dir, "umap", "--dataset", "synthetic_1k", "--models", "pca50,hvg2000,random-proj512,scgpt-human")
    fig_dir = tmp_path / "results" / "synthetic_1k" / "figures"
    for m in ("pca50", "hvg2000", "random-proj512"):
        assert {p.name for p in (fig_dir / m).glob("umap_*.png")} == {
            "umap_cell_type_final.png", "umap_batch_final.png", "umap_n_counts_final.png"}
    assert not (fig_dir / "scgpt-human").exists()
    assert len(list((tmp_path / "results" / "synthetic_1k" / "umap" / "coords").iterdir())) == 3  # scgpt skipped
    _run(cfg_dir, "umap", "--dataset", "synthetic_1k", "--color", "cell_type", "--highlight", "type_1,type_3")

    import pandas as pd

    res = tmp_path / "results" / "synthetic_1k"
    df = pd.read_parquet(res / "alignment.parquet")
    assert set(df["mode"]) == {"final", "grid:max"}
    assert df["calibrated"].between(0, 1).all() and df["p_holm"].notna().all()
    # all three baselines see the same cell-type structure -> strong, significant local alignment
    mk = df[(df["metric"] == "mknn[k=10,distance=cosine]") & (df["mode"] == "final")]
    assert (mk["p_value"] <= 0.05).all() and (mk["calibrated"] > 0).all()
    perf = pd.read_parquet(res / "performance.parquet")
    assert (perf["knn_macro_f1"] > 0.5).all()
    assert list((res / "figures").glob("heatmap_*.png"))


def test_slurm_render(cfg_dir):
    text = render("pfm_test", "pfm-scgpt", "platonic-align extract --model scgpt-human --dataset x", cfg_dir,
                  {"gpu_type": "a100", "time": "01:00:00"})
    assert "#SBATCH --gres=gpu:a100:1" in text and "conda activate pfm-scgpt" in text
    assert "#SBATCH --time=01:00:00" in text and "$(hostname)" in text
    assert text.startswith("#!/bin/bash -l") and "%x_%j.out" in text and "--ntasks-per-node=1" in text
    assert "#SBATCH --mem-per-cpu=" in text and "#SBATCH --partition=gpu" in text
    cpu = render("pfm_cpu", "platonic_align", "true", cfg_dir, {"gpus": 0, "mem": "32G"})
    assert "--gres" not in cpu and "--partition" not in cpu and "#SBATCH --mem=32G" in cpu
    out = _run(cfg_dir, "slurm", "extract", "--models", "scgpt-human,uce-33l", "--datasets", "census_human_5k",
               "--dry-run")
    assert "pfm_uce-33l__census_human_5k.sbatch" in out


def test_slurm_groups(cfg_dir):
    from platonic_align.config import load_models
    from platonic_align.slurm.launcher import format_time, parse_time, plan_extractions, submit_extractions

    specs = load_models(cfg_dir)
    ms = {m: specs[m] for m in ("geneformer-v1-10m", "uce-33l", "pca50")}
    ds = ["census_human_5k", "census_mouse_5k"]
    assert len(plan_extractions(ms, ds, "pair")) == 6
    by_model = plan_extractions(ms, ds, "model")
    assert [j for j, _ in by_model] == ["pfm_geneformer-v1-10m", "pfm_uce-33l", "pfm_pca50"]
    assert all(len(steps) == 2 for _, steps in by_model)
    (job, steps), = plan_extractions(ms, ds, "all", pairs=[("pca50", "census_human_5k"), ("uce-33l", "census_mouse_5k")])
    assert job == "pfm_extract_all" and len(steps) == 2
    assert parse_time("1-02:03:04") == 93784 and format_time(93784) == "1-02:03:04" and parse_time("30") == 1800
    p, = submit_extractions(ms, ds, cfg_dir, dry_run=True, group="all")
    text = p.read_text()
    assert sum(l.startswith("pfm_step ") for l in text.splitlines()) == 6 and "pfm_summary" in text and "conda activate platonic_align" in text
    assert "--time=1-00:00:00" in text and "--gres=gpu:rtx4090:1" in text   # summed, capped at max_time
    p.unlink()
    from platonic_align.slurm.launcher import submit_analysis

    per_ds = submit_analysis(ds, config_dir=cfg_dir, dry_run=True, models=["pca50"])
    assert [p.name for p in per_ds] == [f"pfm_analysis__{d}.sbatch" for d in ds]
    one, = submit_analysis(ds, config_dir=cfg_dir, dry_run=True, models=["pca50"], group="all")
    text = one.read_text()
    assert one.name == "pfm_analysis_all.sbatch" and "--time=20:00:00" in text   # 2 x 10 h analysis limit
    assert sum(l.startswith("pfm_step analysis ") for l in text.splitlines()) == 2 and "--models pca50" in text
    for p in per_ds + [one]:
        p.unlink()
    p, = submit_extractions(ms, ds, cfg_dir, dry_run=True, group="pair", local=True)   # local forces group=all
    assert p.name == "pfm_extract_local.sbatch"
    assert sum(l.startswith("pfm_step ") for l in p.read_text().splitlines()) == 6
    p.unlink()


def test_transcriptformer_adapter(cfg_dir, tmp_path, monkeypatch):
    import subprocess

    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    from platonic_align.config import load_models, load_paths
    from platonic_align.embeddings.adapters.base import get_adapter

    n = 6
    probe = ad.AnnData(sp.csr_matrix(np.random.poisson(1, (n, 4)).astype(np.float32)),
                       obs=pd.DataFrame(index=[f"census_{i}" for i in range(n)]),
                       var=pd.DataFrame({"ensembl_id": [f"ENSG{i:011d}" for i in range(4)]},
                                        index=[f"ENSG{i:011d}" for i in range(4)]))
    probe.uns["platonic_align"] = {"species": "human"}

    def fake_run(cmd, check=True):  # mimics the CLI: obs rebuilt with a RangeIndex, one cell filtered out
        assert "--embedding-layer-index" not in cmd
        inp = ad.read_h5ad(cmd[cmd.index("--data-file") + 1])
        keep = inp.obs.iloc[1:].reset_index(drop=True)
        out = ad.AnnData(obs=keep, obsm={"embeddings": np.random.rand(len(keep), 3).astype(np.float32)})
        out.write_h5ad(Path(cmd[cmd.index("--output-path") + 1]) / cmd[cmd.index("--output-filename") + 1])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    spec = load_models(cfg_dir)["tf-sapiens"]
    res = get_adapter(spec, load_paths(cfg_dir), device="cpu").extract(probe, "x")
    assert res.cell_ids == [f"census_{i}" for i in range(1, n)]
    assert list(res.layers) == [0] and res.final_layer == 0 and res.layers[0].shape == (n - 1, 3)
    with pytest.raises(ValueError):
        get_adapter({**spec, "layers": [3, -1]}, load_paths(cfg_dir), device="cpu").extract(probe, "x")


def test_check(cfg_dir, tmp_path):
    args = ["--config-dir", str(cfg_dir), "check", "--models", "uce-33l,pca50", "--datasets", "synthetic_1k",
            "--no-envs"]
    r = CliRunner().invoke(app, args, catch_exceptions=False)
    assert r.exit_code == 1 and "MISSING" in r.output and "uce:all_tokens.torch" in r.output
    _run(cfg_dir, "prepare-data", "--dataset", "synthetic_1k")
    ck = tmp_path / "checkpoints" / "UCE"
    (ck / "model_files" / "protein_embeddings").mkdir(parents=True)
    for f in ("species_chrom.csv", "species_offsets.pkl", "all_tokens.torch"):
        (ck / "model_files" / f).touch()
    (ck / "33l_8ep_1024t_1280.torch").touch()
    repo = tmp_path / "repos" / "UCE"
    repo.mkdir(parents=True)
    models = yaml.safe_load((cfg_dir / "models.yaml").read_text())
    models["models"]["uce-33l"]["repo"] = str(repo)
    (cfg_dir / "models.yaml").write_text(yaml.safe_dump(models))
    out = _run(cfg_dir, *args[2:])
    assert "0 missing" in out
