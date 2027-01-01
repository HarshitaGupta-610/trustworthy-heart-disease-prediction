import json

import numpy as np
import pandas as pd

from hcp import (conformal, data, experiment, explain, harmonize, metrics, models, report,
                 shift, uq_baselines)


def _fit_stack(n=1500, seed=0):
    X, y, meta = data.load_synthetic(n=n, seed=seed)
    Xtr, ytr, Xc, yc, Xte, yte = experiment.split(X, y, seed)
    m = models.make_stacking(meta, seed, "smote", fast=True, n_jobs=1).fit(Xtr, ytr)
    return m, meta, (Xtr, ytr, Xc, yc, Xte, yte)


def test_aurc_perfect_ranking_beats_random():
    rng = np.random.default_rng(0)
    correct = rng.random(2000) < 0.8
    perfect = uq_baselines.aurc(np.where(correct, 0.0, 1.0), correct)
    shuffled = uq_baselines.aurc(rng.random(2000), correct)
    assert perfect < shuffled and abs(shuffled - 0.2) < 0.03


def test_platt_isotonic_are_monotone_and_in_range():
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = (rng.random(500) < p ** 2).astype(int)
    grid = np.linspace(0, 1, 50)
    for cal in (uq_baselines.Platt(), uq_baselines.Isotonic()):
        out = cal.fit(p, y).predict(grid)
        assert out.min() >= 0 and out.max() <= 1 and np.all(np.diff(out) >= -1e-9)


def test_compare_uncertainty_rows():
    m, meta, (Xtr, ytr, Xc, yc, Xte, yte) = _fit_stack()
    rows = uq_baselines.compare_uncertainty(
        m.predict_proba(Xc), yc, m.predict_proba(Xte), yte,
        np.array([e.predict_proba(Xte)[:, 1] for e in m.estimators_]), 0.05)
    assert {r["method"] for r in rows} == {"platt", "isotonic", "disagreement", "icp"}
    icp = [r for r in rows if r["method"] == "icp"][0]
    assert 0.85 <= icp["coverage"] <= 1.0


def test_no_smote_rows_leak_into_pipeline_outputs():
    """SMOTE must live inside each pipeline so the stacking meta-features stay out-of-fold."""
    m, *_ = _fit_stack()
    for pipe in m.estimators_:
        assert "smote" in pipe.named_steps and list(pipe.named_steps)[0] == "prep"


def test_consensus_shap_shapes_and_normalisation():
    m, meta, (Xtr, ytr, Xc, yc, Xte, yte) = _fit_stack()
    res = explain.consensus_shap(m, Xte, meta, max_n=80)
    F = len(meta["numeric"]) + len(meta["categorical"])
    assert res["local"].shape == (80, F) and len(res["global_"]) == F
    assert abs(res["global_"].sum() - 1) < 1e-6
    assert np.all(np.abs(res["local"]).sum(axis=1) <= 1 + 1e-6)
    top = explain.explain_patient(m, Xte.iloc[[0]], meta, k=3)
    assert len(top) == 3 and abs(top[0]["contribution"]) >= abs(top[2]["contribution"])


def test_run_seed_outputs_and_subgroups():
    X, y, meta = data.load_synthetic(n=1500)
    res, vig = experiment.run_seed(X, y, meta, 0, "smote", fast=True, use_svm=False,
                                   do_shap=True, shap_max_n=60, n_jobs=1)
    assert set(res["predictive"].model) == {"lr", "rf", "xgb", "lgbm", "voting", "stacking"}
    assert set(res["subgroup"].group) == {"female", "male", "age_lt", "age_ge"}
    assert set(res["sweep"].alpha) == set(experiment.SWEEP_ALPHAS)
    assert vig["prediction_set"] and len(vig["drivers"]) == 5
    json.dumps(vig, default=str)


def test_harmonized_views_have_expected_columns(fake_raw):
    for ds, schema in [("cleveland", "clinical"), ("framingham", "clinical"),
                       ("framingham", "population"), ("brfss", "population")]:
        X, y, meta = harmonize.view(ds, schema)
        assert list(X.columns) == meta["numeric"] + meta["categorical"] or \
            set(X.columns) == set(meta["numeric"] + meta["categorical"])
        assert len(X) == len(y) and set(np.unique(y)) <= {0, 1}
    ab = harmonize._age_band(np.array([20, 25, 29, 30, 79, 85]))
    assert ab.tolist() == [1, 2, 2, 3, 12, 13]


def test_shift_evaluates_target_without_recalibration(fake_raw):
    Xs, ys, meta = harmonize.view("framingham", "clinical")
    Xt, yt, _ = harmonize.view("cleveland", "clinical")
    df = shift.evaluate_transfer(Xs, ys, Xt, yt, meta, seed=0, alphas=(0.05, 0.10),
                                 imbalance="smote", fast=True, n_jobs=1)
    assert len(df) == 2 and df[["cov_src", "cov_tgt", "auc_tgt"]].notna().all().all()


def test_loaders_report_clear_error_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW", tmp_path)
    try:
        data.load_cleveland()
    except FileNotFoundError as e:
        assert "README" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError")
