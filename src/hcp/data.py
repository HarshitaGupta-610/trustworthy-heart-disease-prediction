"""Dataset loaders. Raw files go in data/raw/ (see README for download links).

Each loader returns (X: DataFrame, y: ndarray, meta: dict) where meta holds
the numeric / categorical column lists and the sex / age columns used for
subgroup analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _need(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset and place it there "
            "(see README.md, 'Datasets').")
    return path


def load_cleveland():
    """UCI Cleveland: file 'processed.cleveland.data' (no header)."""
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
    df = pd.read_csv(_need(RAW / "processed.cleveland.data"), header=None,
                     names=cols, na_values="?")
    y = (df.pop("num") >= 1).astype(int).to_numpy()
    meta = dict(numeric=["age", "trestbps", "chol", "thalach", "oldpeak", "ca"],
                categorical=["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
                sex_col="sex", sex_female=0, age_col="age", age_cut=55)
    return df, y, meta


def load_framingham():
    """Framingham: file 'framingham.csv' (Kaggle version, target TenYearCHD)."""
    df = pd.read_csv(_need(RAW / "framingham.csv"))
    y = df.pop("TenYearCHD").astype(int).to_numpy()
    df["pulse_pressure"] = df["sysBP"] - df["diaBP"]
    meta = dict(numeric=["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI",
                         "heartRate", "glucose", "pulse_pressure"],
                categorical=["male", "education", "currentSmoker", "BPMeds",
                             "prevalentStroke", "prevalentHyp", "diabetes"],
                sex_col="male", sex_female=0, age_col="age", age_cut=55)
    return df, y, meta


def load_brfss():
    """BRFSS: file 'heart_disease_health_indicators_BRFSS2015.csv'."""
    df = pd.read_csv(_need(RAW / "heart_disease_health_indicators_BRFSS2015.csv"))
    y = df.pop("HeartDiseaseorAttack").astype(int).to_numpy()
    numeric = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]
    categorical = [c for c in df.columns if c not in numeric]
    meta = dict(numeric=numeric, categorical=categorical,
                sex_col="Sex", sex_female=0, age_col="Age", age_cut=8)  # band 8 ~ 55-59
    return df, y, meta


def load_synthetic(n=4000, pos_rate=0.15, seed=0):
    """Imbalanced synthetic data, ONLY for testing the pipeline."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=n, n_features=12, n_informative=6,
                               n_redundant=2, weights=[1 - pos_rate, pos_rate],
                               flip_y=0.03, class_sep=0.8, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(12)])
    rng = np.random.default_rng(seed)
    df["sex"] = rng.integers(0, 2, n)
    df["age"] = rng.integers(30, 80, n)
    meta = dict(numeric=[f"f{i}" for i in range(12)] + ["age"], categorical=["sex"],
                sex_col="sex", sex_female=0, age_col="age", age_cut=55)
    return df, y, meta


LOADERS = {"cleveland": load_cleveland, "framingham": load_framingham,
           "brfss": load_brfss, "synthetic": load_synthetic}


def load(name):
    return LOADERS[name]()
