import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def fake_raw(tmp_path, monkeypatch):
    """Tiny fake files that follow the real datasets' schemas (NOT real data)."""
    from hcp import data
    rng = np.random.default_rng(0)

    n = 220
    cle = pd.DataFrame({
        "age": rng.integers(35, 78, n), "sex": rng.integers(0, 2, n), "cp": rng.integers(1, 5, n),
        "trestbps": rng.integers(95, 200, n), "chol": rng.integers(130, 400, n),
        "fbs": rng.integers(0, 2, n), "restecg": rng.integers(0, 3, n),
        "thalach": rng.integers(90, 200, n), "exang": rng.integers(0, 2, n),
        "oldpeak": rng.uniform(0, 5, n).round(1), "slope": rng.integers(1, 4, n),
        "ca": rng.choice([0, 1, 2, 3, np.nan], n), "thal": rng.choice([3, 6, 7], n)})
    risk = (cle.age - 55) / 20 + cle.cp / 4 + rng.normal(0, 0.8, n)
    cle["num"] = (risk > 0.9).astype(int) * rng.integers(1, 3, n)
    cle.to_csv(tmp_path / "processed.cleveland.data", header=False, index=False, na_rep="?")

    n = 700
    fr = pd.DataFrame({
        "male": rng.integers(0, 2, n), "age": rng.integers(32, 70, n),
        "education": rng.integers(1, 5, n), "currentSmoker": rng.integers(0, 2, n),
        "cigsPerDay": rng.integers(0, 40, n), "BPMeds": rng.integers(0, 2, n),
        "prevalentStroke": 0, "prevalentHyp": rng.integers(0, 2, n),
        "diabetes": rng.integers(0, 2, n), "totChol": rng.integers(150, 330, n).astype(float),
        "sysBP": rng.integers(95, 190, n), "diaBP": rng.integers(60, 110, n),
        "BMI": rng.uniform(18, 40, n).round(1), "heartRate": rng.integers(55, 100, n),
        "glucose": rng.integers(60, 200, n).astype(float)})
    fr.loc[rng.random(n) < 0.05, "totChol"] = np.nan
    p = 1 / (1 + np.exp(-(-2.3 + 0.04 * (fr.age - 50) + 0.01 * (fr.sysBP - 130))))
    fr["TenYearCHD"] = (rng.random(n) < p).astype(int)
    fr.to_csv(tmp_path / "framingham.csv", index=False)

    n = 900
    br = pd.DataFrame({c: rng.integers(0, 2, n) for c in [
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "PhysActivity", "Fruits",
        "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]})
    br["BMI"] = rng.integers(18, 45, n)
    br["Diabetes"] = rng.choice([0, 1, 2], n)
    br["GenHlth"] = rng.integers(1, 6, n)
    br["MentHlth"] = rng.integers(0, 30, n)
    br["PhysHlth"] = rng.integers(0, 30, n)
    br["Age"] = rng.integers(1, 14, n)
    br["Education"] = rng.integers(1, 7, n)
    br["Income"] = rng.integers(1, 9, n)
    p = 1 / (1 + np.exp(-(-3.6 + 0.25 * br.Age + 0.6 * br.HighBP)))
    br.insert(0, "HeartDiseaseorAttack", (rng.random(n) < p).astype(int))
    br.to_csv(tmp_path / "heart_disease_health_indicators_BRFSS2015.csv", index=False)

    monkeypatch.setattr(data, "RAW", tmp_path)
    return tmp_path
