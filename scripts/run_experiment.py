"""Main experiment for one dataset: baselines, stacking, ICP, deferral sweep,
uncertainty-method comparison, subgroup coverage and SHAP consensus.

Usage:
  python scripts/run_experiment.py --dataset cleveland  --seeds 10
  python scripts/run_experiment.py --dataset framingham --seeds 10
  python scripts/run_experiment.py --dataset brfss --seeds 3 --subsample 40000 --no-svm
  python scripts/run_experiment.py --dataset synthetic --seeds 2 --fast   # pipeline check only
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import data, experiment  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(data.LOADERS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--imbalance", choices=["none", "smote", "class_weight"])
    ap.add_argument("--subsample", type=int, default=0, help="stratified subsample size")
    ap.add_argument("--no-svm", action="store_true")
    ap.add_argument("--fast", action="store_true", help="few trees; for smoke tests only")
    ap.add_argument("--shap-seeds", type=int, default=1, help="run SHAP on the first N seeds")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)

    X, y, meta = data.load(a.dataset)
    if a.subsample and a.subsample < len(y):
        X, _, y, _ = train_test_split(X, y, train_size=a.subsample, stratify=y, random_state=0)
    imbalance = a.imbalance or experiment.DEFAULT_IMBALANCE[a.dataset]
    print(f"{a.dataset}: n={len(y)}, positive rate={y.mean():.3f}, imbalance={imbalance}")

    collected, vignette = {}, None
    for seed in range(a.seeds):
        t0 = time.time()
        res, vig = experiment.run_seed(
            X, y, meta, seed, imbalance, alphas=a.alphas, use_svm=not a.no_svm,
            fast=a.fast, do_shap=seed < a.shap_seeds)
        for k, df in res.items():
            collected.setdefault(k, []).append(df)
        vignette = vignette or vig
        print(f"  seed {seed} done in {time.time() - t0:.1f}s", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = dict(predictive="predictive", conformal="conformal", sweep="sweep",
                 uq="uq", subgroup="subgroup", shap="shap")
    for k, dfs in collected.items():
        df = pd.concat(dfs, ignore_index=True)
        if len(df):
            df.to_csv(out / f"{a.dataset}_{names[k]}.csv", index=False)
    if vignette:
        (out / f"{a.dataset}_vignette.json").write_text(json.dumps(vignette, indent=2, default=str))

    pred = pd.concat(collected["predictive"], ignore_index=True)
    conf = pd.concat(collected["conformal"], ignore_index=True)
    print("\n== Predictive performance (mean/std over seeds) ==")
    print(pred.drop(columns="seed").groupby("model").agg(["mean", "std"]).round(3).to_string())
    print("\n== Stacking + conformal (mean over seeds) ==")
    st = conf[conf.model == "stacking"].drop(columns=["seed", "model"])
    print(st.groupby(["alpha", "variant"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
