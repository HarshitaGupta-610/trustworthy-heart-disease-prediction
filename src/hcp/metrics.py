"""Discrimination, calibration and conformal / selective-prediction metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)


def ece(proba, y, n_bins=10):
    """Top-label Expected Calibration Error, equal-width bins on [0.5, 1]."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    idx = np.minimum(((conf - 0.5) / 0.5 * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def predictive_metrics(proba, y):
    pred = proba.argmax(axis=1)
    return {
        "acc": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, proba[:, 1]),
        "ece": ece(proba, y),
        "brier": brier_score_loss(y, proba[:, 1]),
    }


def conformal_metrics(sets, proba, y):
    """sets: (n, 2) boolean prediction-set matrix."""
    n = len(y)
    size = sets.sum(axis=1)
    covered = sets[np.arange(n), y]
    singleton = size == 1
    pred_single = sets.argmax(axis=1)  # the single class when |C| == 1
    acc_all = float((proba.argmax(axis=1) == y).mean())
    sel_acc = float((pred_single[singleton] == y[singleton]).mean()) if singleton.any() else np.nan
    return {
        "coverage": float(covered.mean()),
        "set_size": float(size.mean()),
        "singleton_rate": float(singleton.mean()),
        "defer_rate": float((~singleton).mean()),
        "sel_acc": sel_acc,
        "sel_gain": sel_acc - acc_all if not np.isnan(sel_acc) else np.nan,
        "cov_y0": float(covered[y == 0].mean()),
        "cov_y1": float(covered[y == 1].mean()),
    }
