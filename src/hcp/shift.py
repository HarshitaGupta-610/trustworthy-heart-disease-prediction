"""Cross-dataset distribution-shift evaluation (no recalibration on the target)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import conformal, metrics, models
from .experiment import split


def evaluate_transfer(Xs, ys, Xt, yt, meta, seed, alphas=(0.05,), imbalance="none",
                      fast=False, max_target=20000, n_jobs=-1):
    """Train + calibrate on the source, evaluate on source test AND on the full target."""
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = split(Xs, ys, seed)
    if max_target and len(yt) > max_target:
        Xt, _, yt, _ = train_test_split(Xt, yt, train_size=max_target, stratify=yt,
                                        random_state=seed)
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = models.make_stacking(meta, seed, imbalance, pos_weight, n_jobs, fast).fit(X_tr, y_tr)
    p_cal, p_src, p_tgt = (model.predict_proba(X_cal), model.predict_proba(X_te),
                           model.predict_proba(Xt))
    rows = []
    for alpha in alphas:
        q = conformal.calibrate(p_cal, y_cal, alpha)
        src = metrics.conformal_metrics(conformal.predict_sets(p_src, q), p_src, y_te)
        tgt = metrics.conformal_metrics(conformal.predict_sets(p_tgt, q), p_tgt, yt)
        rows.append(dict(seed=seed, alpha=alpha,
                         auc_src=metrics.predictive_metrics(p_src, y_te)["auc"],
                         auc_tgt=metrics.predictive_metrics(p_tgt, yt)["auc"],
                         cov_src=src["coverage"], cov_tgt=tgt["coverage"],
                         size_tgt=tgt["set_size"], defer_src=src["defer_rate"],
                         defer_tgt=tgt["defer_rate"], pos_rate_src=float(ys.mean()),
                         pos_rate_tgt=float(yt.mean())))
    return pd.DataFrame(rows)
