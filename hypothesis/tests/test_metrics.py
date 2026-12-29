import numpy as np
import pytest
import torch

from platonic_align.metrics import METRICS, get_metric

ALL = sorted(METRICS)


def _data(n=120, dx=16, dy=24, seed=0, shared=True):
    g = np.random.default_rng(seed)
    Z = g.normal(size=(n, 4))
    X = Z @ g.normal(size=(4, dx)) + 0.3 * g.normal(size=(n, dx))
    Y = (Z @ g.normal(size=(4, dy)) if shared else g.normal(size=(n, dy))) + 0.3 * g.normal(size=(n, dy))
    return X.astype(np.float32), Y.astype(np.float32)


def _metric(name):
    return get_metric(name, k=5) if METRICS[name].family == "neighborhood" else get_metric(name)


# cycle-kNN(X, X) < 1 by definition (Eq. 35): kNN graphs are not symmetric, so a point
# need not appear in any of its neighbours' neighbour lists.
@pytest.mark.parametrize("name", [m for m in ALL if m != "cycle_knn"])
def test_identity_is_max(name):
    X, _ = _data()
    m = _metric(name)
    assert m(X, X) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("name", ALL)
def test_fast_permutation_equals_bruteforce(name):
    X, Y = _data()
    m = _metric(name)
    sx, sy = m.prepare(X), m.prepare(Y)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        perm = torch.randperm(X.shape[0], generator=g)
        fast = m.score(sx, sy, perm)
        brute = m(X, Y[perm.numpy()])
        assert fast == pytest.approx(brute, abs=1e-4), (name, fast, brute)


@pytest.mark.parametrize("name", ["cka_linear", "cka_unbiased", "procrustes", "svcca", "mknn", "cknna", "rsa"])
def test_rotation_invariance(name):
    X, Y = _data(dx=16, dy=16)
    Q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(16, 16)))
    m = _metric(name)
    if name == "rsa":  # correlation-distance RSA is not rotation invariant; cosine is
        m = get_metric("rsa", dissimilarity="cosine")
    if name in ("mknn", "cknna", "rsa"):  # cosine-based: invariant to rotation of uncentred features
        a, b = m(X, Y), m(X @ Q, Y)
    else:
        a, b = m(X, Y), m((X - X.mean(0)) @ Q, Y)
    assert a == pytest.approx(b, abs=1e-4)


def test_mknn_matches_set_definition():
    X, Y = _data()
    k = 7
    m = get_metric("mknn", k=k)

    def knn(A):
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        S = A @ A.T
        np.fill_diagonal(S, -np.inf)
        return [set(np.argsort(-row)[:k]) for row in S]

    nx, ny = knn(X), knn(Y)
    ref = np.mean([len(a & b) / k for a, b in zip(nx, ny)])
    assert m(X, Y) == pytest.approx(ref, abs=1e-6)


def test_cknna_matches_dense_definition():
    X, Y = _data()
    k = 6
    m = get_metric("cknna", k=k)

    def dense(A):
        A = torch.nn.functional.normalize(torch.tensor(A), dim=1)
        K = A @ A.T
        S = K.clone()
        S.fill_diagonal_(-float("inf"))
        M = torch.zeros_like(K).scatter_(1, S.topk(k, 1).indices, 1.0)
        return K, M

    def hc(A):
        n = A.shape[0]
        H = torch.eye(n) - 1.0 / n
        return H @ A @ H

    KX, MX = dense(X)
    KY, MY = dense(Y)
    A = MX * MY
    ref = (hc(A * KX) * hc(A * KY)).sum() / (torch.linalg.norm(hc(MX * KX)) * torch.linalg.norm(hc(MY * KY)))
    assert m(X, Y) == pytest.approx(float(ref), abs=1e-5)


def test_cka_linear_matches_formula():
    X, Y = _data()
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    ref = np.linalg.norm(Xc.T @ Yc) ** 2 / (np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc))
    assert get_metric("cka_linear")(X, Y) == pytest.approx(ref, abs=1e-5)


def test_rsa_matches_scipy():
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr

    X, Y = _data(n=60)
    ref = spearmanr(pdist(X, "correlation"), pdist(Y, "correlation")).statistic
    assert get_metric("rsa")(X, Y) == pytest.approx(ref, abs=1e-4)


def test_shared_signal_beats_independent():
    Xs, Ys = _data(shared=True)
    Xi, Yi = _data(shared=False)
    for name in ALL:
        m = _metric(name)
        assert m(Xs, Ys) > m(Xi, Yi), name
