# Trustworthy heart disease risk prediction: stacking + conformal prediction

Complete, reproducible code for the paper *Trustworthy Heart Disease Risk Prediction Using
Ensemble Learning and Conformal Prediction*. One command regenerates every table and figure.

**What it does.** A stacking ensemble (Random Forest, XGBoost, LightGBM -> logistic regression)
produces a probability; split conformal prediction turns it into a *prediction set* with a
coverage guarantee; a set containing both classes means "refer to a clinician"; consensus SHAP
explains each prediction. A Streamlit app shows all of it interactively.

> Research prototype. Not a medical device. See `MODEL_CARD.md`.

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q tests                     # 16 tests, ~35 s, no datasets needed
python scripts/run_experiment.py --dataset synthetic --seeds 2 --fast   # pipeline check only
```

## Datasets (put in `data/raw/`)
| Dataset | File | Source |
|---|---|---|
| UCI Cleveland | `processed.cleveland.data` | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Framingham | `framingham.csv` (target `TenYearCHD`) | Kaggle "Framingham Heart Study" CSV |
| BRFSS indicators | `heart_disease_health_indicators_BRFSS2015.csv` | Kaggle "Heart Disease Health Indicators Dataset" |

The loaders in `src/hcp/data.py` assume the column names of these files. If a download differs,
edit the loader. The tests use fake files with the same schema, **not** real data.

## Reproduce the paper
```bash
./run_all.sh                       # everything (tests, 3 datasets, shift, report, demo model)
# or step by step:
python scripts/run_experiment.py --dataset cleveland  --seeds 10
python scripts/run_experiment.py --dataset framingham --seeds 10
python scripts/run_experiment.py --dataset brfss --seeds 3 --subsample 40000 --no-svm
python scripts/run_shift.py --seeds 5
python scripts/make_report.py      # -> results/tables/*.tex, results/figures/*
```

| Paper element | Produced by | Raw results |
|---|---|---|
| `tab:baseline` | `report.tab_baseline` | `<ds>_predictive.csv` |
| `tab:conformal`, deferral-curve figure | `tab_conformal`, `fig_deferral_curve` | `<ds>_conformal.csv`, `<ds>_sweep.csv` |
| `tab:uncertainty_cmp` | `tab_uncertainty` | `<ds>_uq.csv` |
| `tab:subgroup` | `tab_subgroup` | `<ds>_conformal.csv`, `<ds>_subgroup.csv` |
| `tab:shift` | `tab_shift` | `shift.csv` |
| `tab:ablation` | `tab_ablation` | `<ds>_predictive.csv`, `<ds>_conformal.csv` |
| SHAP figure, patient vignette | `fig_shap_<ds>` | `<ds>_shap.csv`, `<ds>_vignette.json` |

Each generated `tab_*.tex` is a complete `table` environment using the paper's labels. Paste it
over the matching red-placeholder table in `main.tex`.

## Demo app
```bash
python scripts/train_demo_model.py --dataset cleveland
streamlit run app/streamlit_app.py
```
Tab 1: enter a patient, get the prediction set, a Confident / Uncertain badge and SHAP drivers.
Tab 2: move alpha and watch coverage, referral rate and accuracy on decided cases change.

## Layout
```
src/hcp/        conformal.py  metrics.py  models.py  data.py  harmonize.py  shift.py
                uq_baselines.py  explain.py  experiment.py  report.py
scripts/        run_experiment.py  run_shift.py  make_report.py  train_demo_model.py
app/            streamlit_app.py
tests/          conformal validity, leakage guard, SHAP, shift, end-to-end scripts, app smoke test
```

## Design rules that protect the guarantee
* Stratified 60/20/20 split (train / calibration / test) per seed, 10 seeds by default.
* Preprocessing and SMOTE sit inside each model pipeline, so they are fit only on training data
  (and only on the training part of each CV fold). A test asserts this structure.
* The calibration set is used only for conformal thresholds (and post-hoc calibrators).
* Threshold: k-th smallest score, k = ceil((n+1)(1-alpha)); +infinity if k > n.

## Read this before writing the Results section
1. **Binary conformal = a calibrated confidence threshold.** With the score 1 - p(y|x) and two
   classes, Platt scaling, isotonic regression and the conformal set all rank patients by the
   same confidence, so their AURC and selective accuracy at a *matched* deferral rate come out
   (nearly) equal. Do not claim conformal prediction "ranks uncertainty better". Its advantage is
   a threshold with a finite-sample coverage guarantee, whereas thresholding calibrated
   probabilities at 1 - alpha gives no such guarantee (the uq table shows this). Ensemble
   disagreement is a genuinely different ranking.
2. **Marginal coverage can hide minority-class under-coverage.** Report both the marginal and
   Mondrian variants and the extra deferrals Mondrian costs.
3. **Cleveland calibration sets have about 61 patients.** alpha = 0.01 saturates to full sets
   (alpha < 1/(n+1)). Report variability over seeds.
4. **Cross-dataset results mix covariate and label shift** (current CAD vs 10-year CHD vs
   self-reported CHD/MI), and some variables are proxies (see `harmonize.py`).
5. **Class weights / SMOTE change probability scales.** ECE is therefore reported on the
   resampled models' raw outputs; conformal coverage is unaffected because thresholds are
   calibrated on untouched data.
6. Hyperparameters are fixed defaults. If you tune them, do it with CV inside the training split only.

## License
Add a license of your choice before publishing the repository.
