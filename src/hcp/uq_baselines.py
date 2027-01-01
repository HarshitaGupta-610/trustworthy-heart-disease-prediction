"""Alternative uncertainty / deferral methods compared against conformal prediction.

* Platt scaling and isotonic regression: calibrate the stacking probability on the
  calibration set, then defer when max-class confidence < tau.
* Ensemble disagreement: std of the base learners' positive-class probabilities.

Note (binary case): Platt scaling and isotonic regression are monotone maps of the
probability, so they rank patients exactly like the raw probability does. What the
conformal layer adds is a threshold with a finite-sample coverage guarantee, not a
better ranking. The comparison below is built to show exactly that.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from . import conformal, metrics


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p1, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p1)[:, None], y)
        return self

    def predict(self, p1):
        return self.lr.predict_proba(_logit(p1)[:, None])[:, 1]


class Isotonic:
    def fit(self, p1, y):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p1, y)
        return self

    def predict(self, p1):
        return self.iso.predict(p1)


def _two_col(p1):
    return np.c_[1 - p1, p1]


def aurc(uncertainty, correct):
    """Area under the risk-coverage curve (lower is better).

    Patients are ranked from most to least certain (ascending uncertainty);
    risk at coverage k/n is the error rate of the k most certain patients.
    """
    order = np.argsort(uncertainty, kind="stable")
    err = 1.0 - np.asarray(correct, dtype=float)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def _sets_from_threshold(p1, tau):
    """Confident -> {argmax}; otherwise -> {0, 1} (deferred)."""
    conf = np.maximum(p1, 1 - p1)
    sets = np.zeros((len(p1), 2), dtype=bool)
    acc = conf >= tau
    sets[acc, (p1[acc] >= 0.5).astype(int)] = True
    sets[~acc] = True
    return sets


def _matched_sel_acc(uncertainty, pred, y, defer_rate):
    """Defer the highest-uncertainty fraction `defer_rate`; accuracy on the rest."""
    n = len(y)
    n_def = int(round(defer_rate * n))
    order = np.argsort(uncertainty, kind="stable")  # most certain first
    keep = order[: n - n_def]
    return float((pred[keep] == y[keep]).mean()) if len(keep) else np.nan


def compare_uncertainty(p_cal, y_cal, p_te, y_te, base_p1_te, alpha):
    """Rows for Platt, isotonic, disagreement and stacking + ICP at one alpha.

    p_cal, p_te: (n, 2) stacking probabilities; base_p1_te: (K, n_te) positive-class
    probabilities of the K base learners on the test set.
    """
    q = conformal.calibrate(p_cal, y_cal, alpha)
    icp = metrics.conformal_metrics(conformal.predict_sets(p_te, q), p_te, y_te)
    rate = icp["defer_rate"]
    rows = []
    raw_pred = p_te.argmax(axis=1)

    for name, cal in (("platt", Platt()), ("isotonic", Isotonic())):
        cal.fit(p_cal[:, 1], y_cal)
        p1 = cal.predict(p_te[:, 1])
        pred = (p1 >= 0.5).astype(int)
        nominal = metrics.conformal_metrics(_sets_from_threshold(p1, 1 - alpha),
                                            _two_col(p1), y_te)
        unc = 1 - np.maximum(p1, 1 - p1)
        rows.append(dict(method=name, coverage=nominal["coverage"],
                         defer_rate=nominal["defer_rate"], sel_acc_nominal=nominal["sel_acc"],
                         sel_acc_matched=_matched_sel_acc(unc, pred, y_te, rate),
                         aurc=aurc(unc, pred == y_te)))

    dis = np.asarray(base_p1_te).std(axis=0)
    rows.append(dict(method="disagreement", coverage=np.nan, defer_rate=rate,
                     sel_acc_nominal=np.nan,
                     sel_acc_matched=_matched_sel_acc(dis, raw_pred, y_te, rate),
                     aurc=aurc(dis, raw_pred == y_te)))

    conf_unc = 1 - p_te.max(axis=1)
    rows.append(dict(method="icp", coverage=icp["coverage"], defer_rate=rate,
                     sel_acc_nominal=icp["sel_acc"], sel_acc_matched=icp["sel_acc"],
                     aurc=aurc(conf_unc, raw_pred == y_te)))
    return rows
