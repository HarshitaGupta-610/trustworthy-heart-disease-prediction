"""Train the stacking model once and save a bundle for the web API and Streamlit demo.

  python scripts/train_demo_model.py --dataset cleveland
  python scripts/train_demo_model.py --dataset synthetic --fast --out /tmp/demo   # test
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import data, experiment, models  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cleveland", choices=list(data.LOADERS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--subsample", type=int, default=0, help="stratified subsample (use for BRFSS)")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args(argv)

    X, y, meta = data.load(a.dataset)
    if a.subsample and a.subsample < len(y):
        X, _, y, _ = train_test_split(X, y, train_size=a.subsample, stratify=y, random_state=0)
    imb = experiment.DEFAULT_IMBALANCE[a.dataset]
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = experiment.split(X, y, a.seed)
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = models.make_stacking(meta, a.seed, imb, pos_weight, fast=a.fast).fit(X_tr, y_tr)

    # 3-D embedding of patients for the web visualisation: PCA of the model's own
    # preprocessed feature space, fit on the training split only.
    prep = model.estimators_[0].named_steps["prep"]
    pca = PCA(n_components=3, random_state=0).fit(prep.transform(X_tr))
    xyz = pca.transform(prep.transform(X_te))
    scale = float(np.abs(xyz).max()) or 1.0
    defaults = {c: float(X[c].median()) for c in meta["numeric"]}
    defaults.update({c: X[c].mode().iloc[0].item() for c in meta["categorical"]})

    bundle = dict(
        dataset=a.dataset, model=model, meta=meta,
        numeric_info={c: (float(X[c].min()), float(X[c].max()), float(X[c].median()))
                      for c in meta["numeric"]},
        categorical_values={c: sorted(X[c].dropna().unique().tolist()) for c in meta["categorical"]},
        cal_proba=model.predict_proba(X_cal), cal_y=y_cal,
        te_proba=model.predict_proba(X_te), te_y=y_te,
        te_X=X_te.reset_index(drop=True), te_xyz=xyz / scale, pca=pca, xyz_scale=scale,
        defaults=defaults, n_train=int(len(y_tr)), n_cal=int(len(y_cal)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"demo_{a.dataset}.joblib"
    joblib.dump(bundle, path)
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    main()
