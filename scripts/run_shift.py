"""Cross-dataset distribution-shift experiment (no recalibration on the target).

  python scripts/run_shift.py --seeds 5
  python scripts/run_shift.py --seeds 5 --brfss-subsample 40000
Needs all three raw datasets in data/raw/. Pairs: Cleveland<->Framingham (clinical
schema) and Framingham<->BRFSS (population schema).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcp import experiment, harmonize, shift  # noqa: E402

PAIRS = [("clinical", "cleveland", "framingham"), ("clinical", "framingham", "cleveland"),
         ("population", "framingham", "brfss"), ("population", "brfss", "framingham")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05])
    ap.add_argument("--brfss-subsample", type=int, default=40000)
    ap.add_argument("--max-target", type=int, default=20000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)

    rows = []
    for schema, src, tgt in PAIRS:
        Xs, ys, meta = harmonize.view(src, schema)
        Xt, yt, _ = harmonize.view(tgt, schema)
        if src == "brfss" and a.brfss_subsample < len(ys):
            Xs, _, ys, _ = train_test_split(Xs, ys, train_size=a.brfss_subsample,
                                            stratify=ys, random_state=0)
        for seed in range(a.seeds):
            df = shift.evaluate_transfer(Xs, ys, Xt, yt, meta, seed, a.alphas,
                                         experiment.DEFAULT_IMBALANCE[src], a.fast,
                                         a.max_target)
            df.insert(0, "schema", schema)
            df.insert(1, "source", src)
            df.insert(2, "target", tgt)
            rows.append(df)
        print(f"{schema}: {src} -> {tgt} done", flush=True)
    res = pd.concat(rows, ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "shift.csv", index=False)
    print(res.drop(columns="seed").groupby(["schema", "source", "target", "alpha"])
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
