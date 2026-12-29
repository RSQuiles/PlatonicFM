import numpy as np
import pytest
import torch

from platonic_align.calibration import (
    calibrate, calibrate_layers, critical_value, make_permutations, p_value,
)
from platonic_align.metrics import get_metric


def _indep(n, d, seed):
    g = np.random.default_rng(seed)
    return g.normal(size=(n, d)).astype(np.float32), g.normal(size=(n, d)).astype(np.float32)


def _shared(n, d, snr, seed):
    g = np.random.default_rng(seed)
    Z = g.normal(size=(n, 3))
    X = snr * Z @ g.normal(size=(3, d)) + g.normal(size=(n, d))
    Y = snr * Z @ g.normal(size=(3, d)) + g.normal(size=(n, d))
    return X.astype(np.float32), Y.astype(np.float32)


def test_order_statistic_and_pvalue():
    null = np.arange(1, 20, dtype=float)  # K = 19
    assert critical_value(100.0, null, 0.05) == 19.0  # ceil(0.95*20)=19 -> 19th of {1..19,100}
    assert p_value(100.0, null) == pytest.approx(1 / 20)
    assert p_value(0.0, null) == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["cka_linear", "mknn", "rsa", "cknna"])
def test_matches_reference_package(name):
    cs = pytest.importorskip("calibrated_similarity")
    X, Y = _shared(80, 20, 0.5, seed=4)
    m = get_metric(name, k=5) if name in ("mknn", "cknna") else get_metric(name)
    perms = make_permutations(80, 99, seed=7)
    it = iter(perms)
    ref_cal, ref_p, ref_tau = cs.calibrate(torch.tensor(X), torch.tensor(Y), lambda a, b: m(a, b), K=99,
                                            alpha=0.05, perm_fn=lambda n, dev: next(it))
    ours = calibrate(m, X, Y, perms=perms, alpha=0.05)
    assert ours.tau == pytest.approx(float(ref_tau), abs=1e-5)
    assert ours.p_value == pytest.approx(float(ref_p), abs=1e-6)
    assert ours.calibrated == pytest.approx(float(ref_cal), abs=1e-5)


def test_layer_calibration_matches_reference_package():
    cs = pytest.importorskip("calibrated_similarity")
    g = np.random.default_rng(0)
    XL = [g.normal(size=(60, 8)).astype(np.float32) for _ in range(3)]
    YL = [g.normal(size=(60, 10)).astype(np.float32) for _ in range(4)]
    m = get_metric("cka_linear")
    perms = make_permutations(60, 49, seed=3)
    it = iter(perms)
    ref = cs.calibrate_layers([torch.tensor(x) for x in XL], [torch.tensor(y) for y in YL], lambda a, b: m(a, b),
                              agg="max", K=49, perm_fn=lambda n, dev: next(it))
    ours = calibrate_layers(m, XL, YL, agg="max", perms=perms)
    assert ours.aggregate.tau == pytest.approx(float(ref[2]), abs=1e-5)
    assert ours.aggregate.p_value == pytest.approx(float(ref[1]), abs=1e-6)


@pytest.mark.parametrize("name", ["cka_linear", "mknn", "rsa"])
def test_width_confounder_removed(name):
    """Under H0, raw CKA grows with d/n; calibrated scores stay at zero."""
    m = get_metric(name, k=10) if name == "mknn" else get_metric(name)
    raws, cals = [], []
    for d in (16, 256):
        X, Y = _indep(128, d, seed=d)
        r = calibrate(m, X, Y, K=99, seed=1)
        raws.append(r.raw)
        cals.append(r.calibrated)
    if name == "cka_linear":
        assert raws[1] > raws[0] + 0.2  # strong O(d/n) inflation of the raw score
    assert max(cals) < 0.05


def test_type_one_error_controlled():
    m = get_metric("cka_linear")
    rejections = []
    for s in range(60):
        X, Y = _indep(64, 32, seed=100 + s)
        rejections.append(calibrate(m, X, Y, K=99, seed=s).p_value <= 0.05)
    assert np.mean(rejections) <= 0.05 + 2 * np.sqrt(0.05 * 0.95 / 60)


def test_power_with_signal():
    m = get_metric("mknn", k=10)
    X, Y = _shared(200, 32, 2.0, seed=5)
    r = calibrate(m, X, Y, K=199)
    assert r.p_value <= 0.01 and r.calibrated > 0.05


def test_depth_confounder_removed():
    """Raw max over the layer grid inflates with depth under H0; aggregation-aware calibration does not."""
    m = get_metric("cka_linear")
    g = np.random.default_rng(0)
    out = {}
    for L in (1, 8):
        XL = [g.normal(size=(64, 32)).astype(np.float32) for _ in range(L)]
        YL = [g.normal(size=(64, 32)).astype(np.float32) for _ in range(L)]
        out[L] = calibrate_layers(m, XL, YL, agg="max", K=99, seed=L)
    assert out[8].aggregate.raw > out[1].aggregate.raw
    assert out[8].aggregate.calibrated < 0.05 and out[1].aggregate.calibrated < 0.05
