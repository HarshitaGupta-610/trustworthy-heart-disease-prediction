#!/usr/bin/env bash
# Full reproduction: every table and figure in the paper regenerates from this script.
# Needs the three raw datasets in data/raw/ (see README). Expect several hours on a laptop.
set -euo pipefail
SEEDS=${SEEDS:-10}
python -m pytest -q tests
python scripts/run_experiment.py --dataset cleveland  --seeds "$SEEDS"
python scripts/run_experiment.py --dataset framingham --seeds "$SEEDS"
python scripts/run_experiment.py --dataset brfss      --seeds "${BRFSS_SEEDS:-3}" --subsample "${BRFSS_N:-40000}" --no-svm
python scripts/run_shift.py --seeds "${SHIFT_SEEDS:-5}"
python scripts/make_report.py
python scripts/train_demo_model.py --dataset cleveland
echo "Done. Tables: results/tables  Figures: results/figures  Demo: streamlit run app/streamlit_app.py"
