"""FastAPI backend: live inference, conformal prediction sets, SHAP drivers, dataset replay.

  uvicorn api.main:app --port 8000          (run from the project root)
Model bundles are read from models/demo_<dataset>.joblib (see scripts/train_demo_model.py)
and experiment outputs from results/*.csv (see scripts/run_experiment.py).
"""
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import conformal, explain, labels, metrics  # noqa: E402

app = FastAPI(title="Confidence-aware heart disease risk API", version="0.2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("HCP_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"], allow_headers=["*"])

ALPHAS = [round(a, 2) for a in np.arange(0.01, 0.2001, 0.01)]


def models_dir():
    return Path(os.environ.get("HCP_MODELS_DIR", ROOT / "models"))


def results_dir():
    return Path(os.environ.get("HCP_RESULTS_DIR", ROOT / "results"))


@lru_cache(maxsize=8)
def _load(path, mtime):
    return joblib.load(path)


def bundle(ds):
    path = models_dir() / f"demo_{ds}.joblib"
    if not path.exists():
        raise HTTPException(404, f"No trained model for '{ds}'. Run: python scripts/train_demo_model.py "
                                 f"--dataset {ds}")
    return _load(str(path), path.stat().st_mtime)


def thresholds(B, alpha, variant):
    if variant == "mondrian":
        return conformal.calibrate_mondrian(B["cal_proba"], B["cal_y"], alpha)
    return conformal.calibrate(B["cal_proba"], B["cal_y"], alpha)


def status_of(members):
    if members == [1]:
        return "confident_high"
    if members == [0]:
        return "confident_low"
    return "uncertain"


def check(alpha, variant):
    if not 0.01 <= alpha <= 0.20:
        raise HTTPException(422, "alpha must be between 0.01 and 0.20")
    if variant not in ("marginal", "mondrian"):
        raise HTTPException(422, "variant must be 'marginal' or 'mondrian'")


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def _sample_idx(B, n, seed):
    total = len(B["te_y"])
    rng = np.random.default_rng(seed)
    return rng.permutation(total)[: min(n, total)]


# ----------------------------------------------------------------------------- basic info
@app.get("/api/health")
def health():
    return {"status": "ok", "datasets": [p.stem.replace("demo_", "") for p in
                                          sorted(models_dir().glob("demo_*.joblib"))]}


@app.get("/api/datasets")
def datasets():
    out = []
    for p in sorted(models_dir().glob("demo_*.joblib")):
        ds = p.stem.replace("demo_", "")
        B = bundle(ds)
        info = labels.DATASET_INFO.get(ds, dict(name=ds, outcome="", note=""))
        out.append(dict(id=ds, **info, n_test=int(len(B["te_y"])), n_train=B.get("n_train"),
                        n_cal=B.get("n_cal"), positive_rate=float(B["te_y"].mean()),
                        n_features=len(B["meta"]["numeric"]) + len(B["meta"]["categorical"]),
                        has_results=(results_dir() / f"{ds}_predictive.csv").exists()))
    return out


@app.get("/api/schema")
def schema(dataset: str):
    B = bundle(dataset)
    return dict(dataset=dataset, features=labels.describe_schema(
        B["meta"], B["numeric_info"], B["categorical_values"], B.get("defaults", {})))


# ----------------------------------------------------------------------------- prediction
class PredictRequest(BaseModel):
    dataset: str
    alpha: float = Field(0.05, ge=0.01, le=0.20)
    variant: str = "marginal"
    values: dict


def _row(B, values):
    meta = B["meta"]
    cols = list(meta["numeric"]) + list(meta["categorical"])
    row = {}
    for c in cols:
        v = values.get(c, B.get("defaults", {}).get(c))
        if v is None:
            raise HTTPException(422, f"missing value for '{c}'")
        try:
            row[c] = float(v)
        except (TypeError, ValueError):
            raise HTTPException(422, f"'{c}' must be numeric")
    return pd.DataFrame([row])[cols]


@app.post("/api/predict")
def predict(req: PredictRequest):
    check(req.alpha, req.variant)
    B = bundle(req.dataset)
    row = _row(B, req.values)
    proba = B["model"].predict_proba(row)
    q = thresholds(B, req.alpha, req.variant)
    members = [c for c in (0, 1) if conformal.predict_sets(proba, q)[0, c]]
    drivers = explain.explain_patient(B["model"], row, B["meta"], k=6)
    for d in drivers:
        d["label"] = labels.feature_label(d["feature"])
        d["value"] = _num(d["value"])
    prep = B["model"].estimators_[0].named_steps["prep"]
    xyz = np.clip(B["pca"].transform(prep.transform(row))[0] / B["xyz_scale"], -1.2, 1.2)
    st = status_of(members)
    return dict(
        probability=float(proba[0, 1]), set=members, status=st, alpha=req.alpha,
        target_coverage=1 - req.alpha, variant=req.variant,
        message={"confident_high": "Confident: HIGH risk",
                 "confident_low": "Confident: LOW risk",
                 "uncertain": "Uncertain: the model cannot separate the classes at this "
                              "confidence level. Recommend further clinical review."}[st],
        reason=None if st != "uncertain" else
        ("both classes plausible" if len(members) == 2 else "atypical input vs calibration data"),
        drivers=drivers, xyz=[float(v) for v in xyz])


@app.get("/api/sample")
def sample(dataset: str, seed: int = 0):
    """A random held-out test patient (values + true label)."""
    B = bundle(dataset)
    i = int(np.random.default_rng(seed).integers(len(B["te_y"])))
    row = B["te_X"].iloc[i]
    return dict(index=i, values={k: _num(v) if pd.notna(v) else B["defaults"].get(k)
                                 for k, v in row.items()}, true_label=int(B["te_y"][i]))


# ----------------------------------------------------------------------------- dashboard
@app.get("/api/dashboard")
def dashboard(dataset: str):
    B = bundle(dataset)
    out = {}
    for variant in ("marginal", "mondrian"):
        rows = []
        for a in ALPHAS:
            s = conformal.predict_sets(B["te_proba"], thresholds(B, a, variant))
            m = metrics.conformal_metrics(s, B["te_proba"], B["te_y"])
            rows.append(dict(alpha=a, target=1 - a, **{k: _num(v) for k, v in m.items()}))
        out[variant] = rows
    return dict(dataset=dataset, n_cal=int(len(B["cal_y"])), n_test=int(len(B["te_y"])), sweep=out)


# ----------------------------------------------------------------------------- cohort + live stream
@app.get("/api/cohort")
def cohort(dataset: str, n: int = Query(400, ge=20, le=2000), seed: int = 0):
    B = bundle(dataset)
    idx = _sample_idx(B, n, seed)
    xyz = B["te_xyz"][idx]
    return dict(n=int(len(idx)), points=[dict(x=float(a), y=float(b), z=float(c), truth=int(t))
                                         for (a, b, c), t in zip(xyz, B["te_y"][idx])])


@app.get("/api/stream")
def stream(dataset: str, alpha: float = 0.05, variant: str = "marginal",
           n: int = Query(400, ge=20, le=2000), seed: int = 0, delay_ms: int = Query(120, ge=0, le=2000)):
    """Server-sent events: live model inference on held-out patients, one by one."""
    check(alpha, variant)
    B = bundle(dataset)
    idx = _sample_idx(B, n, seed)
    q = thresholds(B, alpha, variant)

    def sse(event, payload):
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n"

    def gen():
        yield sse("meta", dict(n=int(len(idx)), alpha=alpha, variant=variant, target=1 - alpha))
        seen = cov = defer = dec = dec_ok = size = 0
        chunk = 16
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            proba = B["model"].predict_proba(B["te_X"].iloc[part])  # live inference
            sets = conformal.predict_sets(proba, q)
            for j, ti in enumerate(part):
                truth = int(B["te_y"][ti])
                members = [c for c in (0, 1) if sets[j, c]]
                covered = truth in members
                seen += 1
                cov += covered
                size += len(members)
                if len(members) == 1:
                    dec += 1
                    dec_ok += members[0] == truth
                else:
                    defer += 1
                yield sse("patient", dict(
                    k=start + j, index=int(ti), p=float(proba[j, 1]), set=members, truth=truth,
                    status=status_of(members), covered=bool(covered),
                    running=dict(n=seen, coverage=cov / seen, defer_rate=defer / seen,
                                 sel_acc=(dec_ok / dec) if dec else None, set_size=size / seen)))
                if delay_ms:
                    time.sleep(delay_ms / 1000)
        yield sse("done", dict(n=seen))

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ----------------------------------------------------------------------------- experiment results
def _records(df):
    return json.loads(df.to_json(orient="records"))


def _read(ds, kind):
    p = results_dir() / f"{ds}_{kind}.csv"
    return pd.read_csv(p) if p.exists() else None


@app.get("/api/results")
def results(dataset: str):
    pred = _read(dataset, "predictive")
    if pred is None:
        return dict(available=False, dataset=dataset,
                    hint=f"Run: python scripts/run_experiment.py --dataset {dataset}")
    out = dict(available=True, dataset=dataset, n_seeds=int(pred.seed.nunique()))
    g = pred.drop(columns="seed").groupby("model").agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    out["predictive"] = _records(g.reset_index())
    conf = _read(dataset, "conformal")
    if conf is not None:
        st = conf[conf.model == "stacking"].drop(columns=["seed", "model"])
        out["conformal"] = _records(st.groupby(["alpha", "variant"]).mean().reset_index())
    for kind, keys in (("uq", ["alpha", "method"]), ("subgroup", ["alpha", "variant", "group"]),
                       ("sweep", ["alpha", "variant"])):
        d = _read(dataset, kind)
        if d is not None:
            out[kind] = _records(d.drop(columns="seed").groupby(keys).mean().reset_index())
    sh = _read(dataset, "shap")
    if sh is not None:
        out["shap"] = _records(sh.groupby("feature").importance.mean().sort_values(ascending=False)
                               .head(12).reset_index().assign(
                                   label=lambda d: d.feature.map(labels.feature_label)))
    vig = results_dir() / f"{dataset}_vignette.json"
    out["vignette"] = json.loads(vig.read_text()) if vig.exists() else None
    return out


@app.get("/api/shift")
def shift():
    p = results_dir() / "shift.csv"
    if not p.exists():
        return dict(available=False, hint="Run: python scripts/run_shift.py")
    d = pd.read_csv(p).drop(columns="seed")
    return dict(available=True, rows=_records(d.groupby(["schema", "source", "target", "alpha"])
                                              .mean().reset_index()))
