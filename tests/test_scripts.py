import importlib

import pandas as pd


def test_run_experiment_script_end_to_end(tmp_path):
    mod = importlib.import_module("run_experiment")
    mod.main(["--dataset", "synthetic", "--seeds", "1", "--fast", "--no-svm",
              "--out", str(tmp_path)])
    for k in ("predictive", "conformal", "sweep", "uq", "subgroup", "shap"):
        assert (tmp_path / f"synthetic_{k}.csv").exists(), k
    assert (tmp_path / "synthetic_vignette.json").exists()


def test_scripts_on_fake_real_schemas(fake_raw, tmp_path):
    exp = importlib.import_module("run_experiment")
    sft = importlib.import_module("run_shift")
    for ds in ("cleveland", "framingham", "brfss"):
        exp.main(["--dataset", ds, "--seeds", "1", "--fast", "--no-svm", "--out", str(tmp_path)])
    sft.main(["--seeds", "1", "--fast", "--out", str(tmp_path), "--brfss-subsample", "400",
              "--max-target", "400"])
    shift = pd.read_csv(tmp_path / "shift.csv")
    assert len(shift) == 4

    from hcp import report
    tables = report.build_tables(tmp_path, tmp_path / "tables")
    figs = report.build_figures(tmp_path, tmp_path / "figures")
    assert len(tables) == 6 and "fig_deferral_curve" in figs and "fig_shap_brfss" in figs
    t = (tmp_path / "tables" / "tab_baseline.tex").read_text()
    assert "UCI Cleveland" in t and "Framingham" in t and "CDC BRFSS" in t
    assert "--" not in (tmp_path / "tables" / "tab_shift.tex").read_text().split("\\midrule")[1]


def test_streamlit_app_smoke(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    trainer = importlib.import_module("train_demo_model")
    path = trainer.main(["--dataset", "synthetic", "--fast", "--out", str(tmp_path)])
    monkeypatch.setenv("HCP_MODEL", str(path))
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=180).run()
    assert not at.exception
    at.sidebar.slider[0].set_value(0.20)
    at.run()
    assert not at.exception and len(at.metric) == 4
