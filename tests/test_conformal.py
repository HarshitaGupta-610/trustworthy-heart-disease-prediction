import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hcp import conformal, metrics  # noqa: E402


def _pool(seed=0, n=6000):
    X, y = make_classification(n_samples=n, n_features=10, n_informative=5,
                               weights=[0.85, 0.15], flip_y=0.05, random_state=seed)
    clf = LogisticRegression(max_iter=1000).fit(X[:1000], y[:1000])
    return clf.predict_proba(X[1000:]), y[1000:]


def test_marginal_coverage_is_valid_and_not_too_conservative():
    proba, y = _pool()
    rng = np.random.default_rng(1)
    n_cal, alpha, covs = 300, 0.05, []
    for _ in range(300):
        idx = rng.permutation(len(y))
        cal, te = idx[:n_cal], idx[n_cal:n_cal + 1500]
        q = conformal.calibrate(proba[cal], y[cal], alpha)
        sets = conformal.predict_sets(proba[te], q)
        covs.append(sets[np.arange(len(te)), y[te]].mean())
    mean_cov = float(np.mean(covs))
    assert 1 - alpha - 0.005 <= mean_cov <= 1 - alpha + 1 / (n_cal + 1) + 0.01


def test_mondrian_gives_per_class_coverage():
    proba, y = _pool(seed=3)
    rng = np.random.default_rng(2)
    alpha, c0, c1 = 0.10, [], []
    for _ in range(200):
        idx = rng.permutation(len(y))
        cal, te = idx[:600], idx[600:2500]
        q = conformal.calibrate_mondrian(proba[cal], y[cal], alpha)
        m = metrics.conformal_metrics(conformal.predict_sets(proba[te], q), proba[te], y[te])
        c0.append(m["cov_y0"]); c1.append(m["cov_y1"])
    assert np.mean(c0) >= 1 - alpha - 0.01
    assert np.mean(c1) >= 1 - alpha - 0.02


def test_threshold_saturates_when_alpha_below_one_over_n_plus_one():
    p = np.tile([0.3, 0.7], (10, 1))
    y = np.ones(10, dtype=int)
    q = conformal.calibrate(p, y, alpha=0.01)  # k = ceil(11 * 0.99) = 11 > 10
    assert np.isinf(q)
    assert conformal.predict_sets(p, q).all()


def test_ece_perfectly_calibrated_is_small():
    rng = np.random.default_rng(0)
    p1 = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p1).astype(int)
    assert metrics.ece(np.c_[1 - p1, p1], y) < 0.02
