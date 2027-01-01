"""SHAP-based consensus explanations for the stacking ensemble.

TreeSHAP is computed for each tree base learner (RF, XGBoost, LightGBM). One-hot
columns are summed back to the original clinical feature (SHAP is additive, so this
is exact). Per model, values are normalised so that |phi| sums to 1 per patient (local)
or mean |phi| sums to 1 (global); the consensus is the mean across models.
"""
import warnings

import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", message="LightGBM binary classifier.*")


def _orig_name(feat, categorical):
    kind, rest = feat.split("__", 1)
    if kind == "num":
        return rest
    for c in sorted(categorical, key=len, reverse=True):
        if rest == c or rest.startswith(c + "_"):
            return c
    return rest


def _positive_class_shap(clf, Xt):
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def consensus_shap(stacking, X, meta, max_n=500, seed=0):
    """Return dict(features, index, local (n, F), global_ (F,), per_model {name: (F,)})."""
    if len(X) > max_n:
        X = X.sample(max_n, random_state=seed)
    features = list(meta["numeric"]) + list(meta["categorical"])
    local_k, global_k, per_model = [], [], {}
    for name, pipe in zip(stacking.named_estimators_.keys(), stacking.estimators_):
        prep = pipe.named_steps["prep"]
        Xt = prep.transform(X)
        names = prep.get_feature_names_out()
        sv = _positive_class_shap(pipe.named_steps["clf"], Xt)
        df = pd.DataFrame(sv, columns=[_orig_name(n, meta["categorical"]) for n in names])
        df = df.T.groupby(level=0).sum().T[features]
        v = df.to_numpy()
        denom = np.abs(v).sum(axis=1, keepdims=True)
        local_k.append(v / np.where(denom == 0, 1, denom))
        g = np.abs(v).mean(axis=0)
        g = g / g.sum() if g.sum() > 0 else g
        global_k.append(g)
        per_model[name] = g
    return dict(features=features, index=X.index, local=np.mean(local_k, axis=0),
                global_=np.mean(global_k, axis=0), per_model=per_model)


def explain_patient(stacking, x_row, meta, k=5):
    """Top-k signed drivers for one patient (DataFrame with a single row)."""
    res = consensus_shap(stacking, x_row, meta, max_n=1)
    phi = res["local"][0]
    order = np.argsort(-np.abs(phi))[:k]
    return [dict(feature=res["features"][i], value=x_row.iloc[0][res["features"][i]],
                 contribution=float(phi[i]),
                 direction="raises risk" if phi[i] > 0 else "lowers risk") for i in order]
