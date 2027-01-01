"""Split (inductive) conformal prediction for binary classification.

Nonconformity score: s = 1 - p_hat(y | x).
Threshold: k-th smallest calibration score, k = ceil((n + 1)(1 - alpha));
if k > n the threshold is +inf (the set is then always {0, 1}).
Prediction set: C(x) = {y : 1 - p_hat(y | x) <= q}.
"""
import numpy as np


def _scores(proba, y):
    """proba: (n, 2) class probabilities, y: (n,) labels in {0, 1}."""
    return 1.0 - proba[np.arange(len(y)), y]


def _threshold(scores, alpha):
    n = len(scores)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def calibrate(proba_cal, y_cal, alpha):
    """Marginal threshold q_hat."""
    return _threshold(_scores(proba_cal, y_cal), alpha)


def calibrate_mondrian(proba_cal, y_cal, alpha):
    """Class-conditional thresholds {q_0, q_1}."""
    s = _scores(proba_cal, y_cal)
    return np.array([_threshold(s[y_cal == c], alpha) for c in (0, 1)])


def predict_sets(proba, q):
    """Boolean matrix (n, 2): entry [i, c] is True if class c is in C(x_i).

    q may be a scalar (marginal) or an array of 2 thresholds (Mondrian).
    """
    q = np.broadcast_to(np.asarray(q, dtype=float), (2,))
    return (1.0 - proba) <= q[None, :]
