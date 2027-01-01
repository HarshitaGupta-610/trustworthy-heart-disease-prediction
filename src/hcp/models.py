"""Base learners, soft voting and the leakage-free stacking ensemble.

Every model is an imblearn Pipeline: preprocessing -> (optional SMOTE) -> classifier.
Because SMOTE sits inside the pipeline, it is re-fit on the training part of
each cross-validation fold, so no synthetic sample ever reaches a validation
fold, the calibration set or the test set.
"""
import lightgbm as lgb
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC


def make_preprocessor(numeric, categorical):
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", MinMaxScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def _pipe(meta, clf, imbalance, seed):
    steps = [("prep", make_preprocessor(meta["numeric"], meta["categorical"]))]
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def base_learners(meta, seed, imbalance="none", pos_weight=1.0, n_jobs=-1, fast=False):
    """RF, XGBoost, LightGBM. fast=True uses far fewer trees (tests / smoke runs)."""
    n_rf, n_gb = (100, 60) if fast else (500, 300)
    cw = "balanced" if imbalance == "class_weight" else None
    spw = pos_weight if imbalance == "class_weight" else 1.0
    return {
        "rf": _pipe(meta, RandomForestClassifier(
            n_estimators=n_rf, class_weight=cw, n_jobs=n_jobs, random_state=seed),
            imbalance, seed),
        "xgb": _pipe(meta, xgb.XGBClassifier(
            n_estimators=n_gb, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
            n_jobs=n_jobs, random_state=seed), imbalance, seed),
        "lgbm": _pipe(meta, lgb.LGBMClassifier(
            n_estimators=n_gb, learning_rate=0.05, num_leaves=31, class_weight=cw,
            verbose=-1, n_jobs=n_jobs, random_state=seed), imbalance, seed),
    }


def make_stacking(meta, seed, imbalance="none", pos_weight=1.0, n_jobs=-1, fast=False):
    """Stacking: out-of-fold probabilities of RF/XGB/LGBM -> logistic regression."""
    base = base_learners(meta, seed, imbalance, pos_weight, n_jobs, fast)
    return StackingClassifier(
        estimators=list(base.items()),
        final_estimator=LogisticRegression(C=1.0, max_iter=2000),
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        stack_method="predict_proba", passthrough=False)


def all_models(meta, seed, imbalance="none", pos_weight=1.0, use_svm=True,
               n_jobs=-1, fast=False):
    cw = "balanced" if imbalance == "class_weight" else None
    models = {"lr": _pipe(meta, LogisticRegression(max_iter=2000, class_weight=cw),
                          imbalance, seed)}
    if use_svm:
        svm = CalibratedClassifierCV(SVC(class_weight=cw, random_state=seed),
                                     method="sigmoid", cv=5, ensemble=False)
        models["svm"] = _pipe(meta, svm, imbalance, seed)
    base = base_learners(meta, seed, imbalance, pos_weight, n_jobs, fast)
    models.update(base)
    models["voting"] = VotingClassifier(list(base.items()), voting="soft")
    models["stacking"] = make_stacking(meta, seed, imbalance, pos_weight, n_jobs, fast)
    return models
