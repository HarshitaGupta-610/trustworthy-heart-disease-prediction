import importlib
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("models")
    r = tmp_path_factory.mktemp("results")
    trainer = importlib.import_module("train_demo_model")
    trainer.main(["--dataset", "synthetic", "--fast", "--out", str(d)])
    exp = importlib.import_module("run_experiment")
    exp.main(["--dataset", "synthetic", "--seeds", "1", "--fast", "--no-svm", "--out", str(r)])
    mp.setenv("HCP_MODELS_DIR", str(d))
    mp.setenv("HCP_RESULTS_DIR", str(r))
    from api import main
    yield TestClient(main.app)
    mp.undo()


def test_health_and_datasets(client):
    assert client.get("/api/health").json()["datasets"] == ["synthetic"]
    ds = client.get("/api/datasets").json()[0]
    assert ds["id"] == "synthetic" and ds["n_test"] > 0 and ds["has_results"]


def test_schema_and_sample_roundtrip_predict(client):
    feats = client.get("/api/schema", params={"dataset": "synthetic"}).json()["features"]
    assert {f["type"] for f in feats} == {"number", "select"}
    s = client.get("/api/sample", params={"dataset": "synthetic", "seed": 3}).json()
    r = client.post("/api/predict", json=dict(dataset="synthetic", alpha=0.05, values=s["values"]))
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["probability"] <= 1 and j["status"] in {"confident_high", "confident_low", "uncertain"}
    assert len(j["drivers"]) == 6 and len(j["xyz"]) == 3 and all("label" in d for d in j["drivers"])


def test_predict_uses_defaults_and_validates(client):
    assert client.post("/api/predict", json=dict(dataset="synthetic", values={})).status_code == 200
    assert client.post("/api/predict", json=dict(dataset="synthetic", alpha=0.5, values={})).status_code == 422
    assert client.post("/api/predict", json=dict(dataset="synthetic", variant="x", values={})).status_code == 422
    assert client.post("/api/predict", json=dict(dataset="nope", values={})).status_code == 404
    assert client.post("/api/predict", json=dict(dataset="synthetic", values={"f0": "abc"})).status_code == 422


def test_smaller_alpha_never_shrinks_sets(client):
    d = client.get("/api/dashboard", params={"dataset": "synthetic"}).json()["sweep"]["marginal"]
    sizes = [r["set_size"] for r in d]
    assert all(a >= b - 1e-9 for a, b in zip(sizes, sizes[1:]))  # alpha increases -> sets shrink


def test_cohort_and_stream_consistent(client):
    c = client.get("/api/cohort", params={"dataset": "synthetic", "n": 40, "seed": 1}).json()
    assert c["n"] == 40 and all(-1.01 <= p["x"] <= 1.01 for p in c["points"])
    with client.stream("GET", "/api/stream", params=dict(dataset="synthetic", n=40, seed=1,
                                                         delay_ms=0)) as r:
        text = "".join(r.iter_text())
    events = [e for e in text.split("\n\n") if e.strip()]
    assert events[0].startswith("event: meta") and events[-1].startswith("event: done")
    pats = [json.loads(e.split("data: ")[1]) for e in events if e.startswith("event: patient")]
    assert len(pats) == 40 and [p["k"] for p in pats] == list(range(40))
    assert pats[-1]["running"]["n"] == 40
    assert abs(pats[-1]["running"]["coverage"] - sum(p["covered"] for p in pats) / 40) < 1e-9


def test_results_endpoints(client):
    r = client.get("/api/results", params={"dataset": "synthetic"}).json()
    assert r["available"] and {"predictive", "conformal", "uq", "subgroup", "sweep", "shap"} <= set(r)
    assert client.get("/api/results", params={"dataset": "cleveland"}).json()["available"] is False
    assert client.get("/api/shift").json()["available"] is False
