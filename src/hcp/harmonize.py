"""Shared-feature views of the datasets for cross-dataset shift experiments.

clinical   (5 features): age, sex (1 = male), sbp, chol, diabetes.
             Cleveland <-> Framingham. Cleveland has no diabetes variable, so fasting
             blood sugar > 120 mg/dL is used as a proxy there.
population (7 features): age_band (BRFSS 13-level bands), sex, hypertension,
             high_chol, diabetes, bmi, smoker. Framingham <-> BRFSS.
             Framingham: high_chol = total cholesterol >= 240; smoker = current smoker
             (BRFSS 'Smoker' means >= 100 lifetime cigarettes, so definitions differ).

NOTE: the outcome also differs between sources (current CAD, 10-year incident CHD,
self-reported CHD/MI), so cross-dataset shift here mixes covariate AND label shift.
"""
import numpy as np
import pandas as pd

from . import data

SCHEMAS = {
    "clinical": dict(numeric=["age", "sbp", "chol"], categorical=["sex", "diabetes"]),
    "population": dict(numeric=["age_band", "bmi"],
                       categorical=["sex", "hypertension", "high_chol", "diabetes", "smoker"]),
}


def _age_band(age):
    """BRFSS bands: 1 = 18-24, 2 = 25-29, ..., 13 = 80+."""
    return np.where(age < 25, 1, np.minimum(2 + (age - 25) // 5, 13)).astype(float)


def view(dataset, schema):
    meta = dict(SCHEMAS[schema])
    key = (dataset, schema)
    if key == ("cleveland", "clinical"):
        X, y, _ = data.load_cleveland()
        out = pd.DataFrame({"age": X["age"], "sex": X["sex"], "sbp": X["trestbps"],
                            "chol": X["chol"], "diabetes": X["fbs"]})
    elif key == ("framingham", "clinical"):
        X, y, _ = data.load_framingham()
        out = pd.DataFrame({"age": X["age"], "sex": X["male"], "sbp": X["sysBP"],
                            "chol": X["totChol"], "diabetes": X["diabetes"]})
    elif key == ("framingham", "population"):
        X, y, _ = data.load_framingham()
        hc = (X["totChol"] >= 240).astype(float).where(X["totChol"].notna())
        out = pd.DataFrame({"age_band": _age_band(X["age"].to_numpy()), "sex": X["male"],
                            "hypertension": X["prevalentHyp"], "high_chol": hc,
                            "diabetes": X["diabetes"], "bmi": X["BMI"],
                            "smoker": X["currentSmoker"]})
    elif key == ("brfss", "population"):
        X, y, _ = data.load_brfss()
        out = pd.DataFrame({"age_band": X["Age"].astype(float), "sex": X["Sex"],
                            "hypertension": X["HighBP"], "high_chol": X["HighChol"],
                            "diabetes": (X["Diabetes"] == 2).astype(float), "bmi": X["BMI"],
                            "smoker": X["Smoker"]})
    else:
        raise ValueError(f"No harmonised view for {key}")
    return out.reset_index(drop=True), np.asarray(y), meta
