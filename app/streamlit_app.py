"""Confidence-aware heart disease risk demo (research prototype, not medical advice).

  python scripts/train_demo_model.py --dataset cleveland
  streamlit run app/streamlit_app.py
Set HCP_MODEL=/path/to/demo_xxx.joblib to use another bundle.
"""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import conformal, explain, metrics  # noqa: E402

MODEL_PATH = os.environ.get("HCP_MODEL", str(ROOT / "models" / "demo_cleveland.joblib"))
LABELS = {
    "age": "Age (years)", "sex": "Sex (1 = male)", "cp": "Chest pain type (1-4)",
    "trestbps": "Resting blood pressure (mmHg)", "chol": "Serum cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar > 120 mg/dL", "restecg": "Resting ECG (0-2)",
    "thalach": "Maximum heart rate", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression", "slope": "ST slope (1-3)", "ca": "Major vessels (0-3)",
    "thal": "Thalassemia (3, 6, 7)", "male": "Sex (1 = male)", "sysBP": "Systolic BP",
    "diaBP": "Diastolic BP", "totChol": "Total cholesterol", "BMI": "BMI",
    "glucose": "Glucose", "heartRate": "Heart rate",
}

st.set_page_config(page_title="Confidence-aware heart risk", layout="wide")
st.title("Confidence-aware heart disease risk")
st.warning("Research prototype built on public datasets. It is NOT a medical device and "
           "must not be used for diagnosis or treatment decisions.")


@st.cache_resource
def load_bundle(path):
    return joblib.load(path)


if not Path(MODEL_PATH).exists():
    st.error(f"Model bundle not found: {MODEL_PATH}\n\nRun "
             "`python scripts/train_demo_model.py --dataset cleveland` first.")
    st.stop()
B = load_bundle(MODEL_PATH)
meta, model = B["meta"], B["model"]

st.sidebar.header("Settings")
alpha = st.sidebar.slider("Miscoverage level alpha", 0.01, 0.20, 0.05, 0.01,
                          help="Target coverage is 1 - alpha. Smaller alpha = more caution, "
                               "more referrals.")
variant = st.sidebar.radio("Calibration", ["Standard", "Class-conditional (Mondrian)"])
st.sidebar.caption(f"Target coverage: {100 * (1 - alpha):.0f}%")


def thresholds(a):
    if variant == "Standard":
        return conformal.calibrate(B["cal_proba"], B["cal_y"], a)
    return conformal.calibrate_mondrian(B["cal_proba"], B["cal_y"], a)


tab1, tab2, tab3 = st.tabs(["Patient prediction", "Trade-off dashboard", "About"])

with tab1:
    st.subheader("Enter patient values")
    values, cols = {}, st.columns(3)
    for i, c in enumerate(list(meta["numeric"]) + list(meta["categorical"])):
        with cols[i % 3]:
            label = LABELS.get(c, c)
            if c in meta["numeric"]:
                lo, hi, med = B["numeric_info"][c]
                values[c] = st.number_input(label, min_value=lo, max_value=hi, value=med, key=c)
            else:
                values[c] = st.selectbox(label, B["categorical_values"][c], key=c)
    row = pd.DataFrame([values])[list(meta["numeric"]) + list(meta["categorical"])]
    proba = model.predict_proba(row)
    sets = conformal.predict_sets(proba, thresholds(alpha))[0]
    members = [c for c in (0, 1) if sets[c]]

    st.subheader("Result")
    c1, c2 = st.columns([1, 2])
    c1.metric("Model probability of disease", f"{proba[0, 1]:.1%}")
    c1.write(f"Prediction set at alpha = {alpha:.2f}: "
             f"**{{{', '.join('High risk' if m else 'Low risk' for m in members)}}}**")
    if members == [1]:
        c2.error("Confident: HIGH risk")
    elif members == [0]:
        c2.success("Confident: LOW risk")
    else:
        c2.warning("Uncertain: the model cannot separate the classes at this confidence "
                   "level. Recommend further clinical review.")
    st.caption("A prediction set contains the true class with probability at least 1 - alpha "
               "on average over patients, if new patients resemble the calibration data.")

    st.subheader("Why? Top drivers (consensus SHAP across the three base learners)")
    drivers = pd.DataFrame(explain.explain_patient(model, row, meta, k=6))
    drivers["feature"] = drivers["feature"].map(lambda f: LABELS.get(f, f))
    st.bar_chart(drivers.set_index("feature")["contribution"])
    st.dataframe(drivers, hide_index=True)

with tab2:
    st.subheader("Deferral versus reliability on held-out test data")
    rows = []
    for a in np.round(np.arange(0.01, 0.21, 0.01), 2):
        s = conformal.predict_sets(B["te_proba"], thresholds(a))
        m = metrics.conformal_metrics(s, B["te_proba"], B["te_y"])
        rows.append(dict(alpha=a, coverage=m["coverage"], deferral_rate=m["defer_rate"],
                         accuracy_on_decided=m["sel_acc"], avg_set_size=m["set_size"]))
    sweep = pd.DataFrame(rows)
    cur = sweep[np.isclose(sweep.alpha, alpha)].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("Empirical coverage", f"{cur.coverage:.1%}", f"target {1 - alpha:.0%}")
    k2.metric("Patients referred to clinician", f"{cur.deferral_rate:.1%}")
    k3.metric("Accuracy on decided patients", f"{cur.accuracy_on_decided:.1%}")
    st.line_chart(sweep.set_index("alpha")[["coverage", "deferral_rate", "accuracy_on_decided"]])
    st.dataframe(sweep.round(3), hide_index=True)
    st.caption("Test-set size is limited, so values fluctuate. See the paper for multi-seed results.")

with tab3:
    st.markdown("""
**Method.** Random Forest, XGBoost and LightGBM are stacked with a logistic-regression
meta-learner. Split conformal prediction turns the stacked probability into a prediction
set; a set containing both classes means *refer to a clinician*. SHAP explains which
features drive each prediction.

**Limits.** Coverage is marginal (not per patient), assumes the new patient resembles the
calibration data, and was evaluated only on public retrospective datasets. See `MODEL_CARD.md`.
""")
