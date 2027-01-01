"""One full seed of the main experiment (all models fitted once, all analyses reused)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import conformal, explain, metrics, models, uq_baselines

DEFAULT_IMBALANCE = {"cleveland": "none", "framingham": "smote",
                     "brfss": "class_weight", "synthetic": "smote"}
SWEEP_ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]


def split(X, y, seed):
    """Stratified 60 / 20 / 20 train / calibration / test split."""
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed)
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return X_tr, y_tr, X_cal, y_cal, X_te, y_te


def subgroup_masks(X_te, meta):
    """Boolean masks for sex and age subgroups (empty dict if columns are absent)."""
    out = {}
    if meta.get("sex_col") in X_te.columns:
        f = (X_te[meta["sex_col"]] == meta["sex_female"]).to_numpy()
        out["female"], out["male"] = f, ~f
    if meta.get("age_col") in X_te.columns:
        young = (X_te[meta["age_col"]] < meta["age_cut"]).to_numpy()
        out["age_lt"], out["age_ge"] = young, ~young
    return out


def run_seed(X, y, meta, seed, imbalance, alphas=(0.05, 0.10), sweep_alphas=SWEEP_ALPHAS,
             use_svm=True, fast=False, do_shap=False, shap_max_n=300, n_jobs=-1):
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = split(X, y, seed)
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    out = {k: [] for k in ("predictive", "conformal", "sweep", "uq", "subgroup", "shap")}
    probs = {}

    for name, model in models.all_models(meta, seed, imbalance, pos_weight,
                                         use_svm=use_svm, n_jobs=n_jobs, fast=fast).items():
        model.fit(X_tr, y_tr)
        p_cal, p_te = model.predict_proba(X_cal), model.predict_proba(X_te)
        probs[name] = (p_cal, p_te)
        out["predictive"].append(dict(seed=seed, model=name,
                                      **metrics.predictive_metrics(p_te, y_te)))
        for alpha in alphas:
            thr = {"marginal": conformal.calibrate(p_cal, y_cal, alpha),
                   "mondrian": conformal.calibrate_mondrian(p_cal, y_cal, alpha)}
            for variant, q in thr.items():
                sets = conformal.predict_sets(p_te, q)
                out["conformal"].append(dict(seed=seed, model=name, alpha=alpha, variant=variant,
                                             **metrics.conformal_metrics(sets, p_te, y_te)))
        if name == "stacking":
            stacking = model

    p_cal_s, p_te_s = probs["stacking"]
    # accuracy-deferral sweep (ICP on stacking); AURC uses the confidence ranking
    aurc_s = uq_baselines.aurc(1 - p_te_s.max(axis=1), p_te_s.argmax(axis=1) == y_te)
    for alpha in sweep_alphas:
        for variant, q in (("marginal", conformal.calibrate(p_cal_s, y_cal, alpha)),
                           ("mondrian", conformal.calibrate_mondrian(p_cal_s, y_cal, alpha))):
            m = metrics.conformal_metrics(conformal.predict_sets(p_te_s, q), p_te_s, y_te)
            out["sweep"].append(dict(seed=seed, alpha=alpha, variant=variant, aurc=aurc_s, **m))

    # uncertainty-method comparison
    base_p1 = np.array([est.predict_proba(X_te)[:, 1] for est in stacking.estimators_])
    for alpha in alphas:
        for row in uq_baselines.compare_uncertainty(p_cal_s, y_cal, p_te_s, y_te, base_p1, alpha):
            out["uq"].append(dict(seed=seed, alpha=alpha, **row))

    # subgroup coverage
    masks = subgroup_masks(X_te, meta)
    for alpha in alphas:
        for variant, q in (("marginal", conformal.calibrate(p_cal_s, y_cal, alpha)),
                           ("mondrian", conformal.calibrate_mondrian(p_cal_s, y_cal, alpha))):
            sets = conformal.predict_sets(p_te_s, q)
            for g, mk in masks.items():
                if mk.sum() < 5:
                    continue
                m = metrics.conformal_metrics(sets[mk], p_te_s[mk], y_te[mk])
                out["subgroup"].append(dict(seed=seed, alpha=alpha, variant=variant, group=g,
                                            n=int(mk.sum()), coverage=m["coverage"],
                                            set_size=m["set_size"], defer_rate=m["defer_rate"]))

    vignette = None
    if do_shap:
        res = explain.consensus_shap(stacking, X_te, meta, max_n=shap_max_n, seed=seed)
        for f, g in zip(res["features"], res["global_"]):
            out["shap"].append(dict(seed=seed, feature=f, importance=float(g),
                                    **{f"imp_{k}": float(v[res['features'].index(f)])
                                       for k, v in res["per_model"].items()}))
        q = conformal.calibrate(p_cal_s, y_cal, 0.05)
        sets = conformal.predict_sets(p_te_s, q)
        uncertain = np.where(sets.sum(axis=1) != 1)[0]
        i = int(uncertain[0]) if len(uncertain) else 0
        row = X_te.iloc[[i]]
        vignette = dict(seed=seed, alpha=0.05, true_label=int(y_te[i]),
                        p_disease=float(p_te_s[i, 1]),
                        prediction_set=[c for c in (0, 1) if sets[i, c]],
                        deferred=bool(sets[i].sum() != 1),
                        drivers=explain.explain_patient(stacking, row, meta, k=5),
                        features={k: (None if pd.isna(v) else float(v))
                                  for k, v in row.iloc[0].items()})
    return {k: pd.DataFrame(v) for k, v in out.items()}, vignette
