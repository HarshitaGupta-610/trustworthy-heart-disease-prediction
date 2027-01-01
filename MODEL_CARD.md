# Model card: confidence-aware heart disease risk model (research prototype)

## Model details
* Stacking ensemble: Random Forest, XGBoost, LightGBM (level 0) -> logistic regression (level 1),
  5-fold out-of-fold meta-features, fold-isolated SMOTE or class weights.
* Uncertainty: split conformal prediction (marginal and class-conditional). Output is a
  prediction set; a set that is not a singleton triggers "refer to clinician".
* Explanations: consensus TreeSHAP over the three base learners.
* Authors: Harshita Gupta, Archi (IGDTUW). Version: 0.1 (research code).

## Intended use
* Studying how prediction sets, deferral and explanations behave on public tabular heart disease data.
* Teaching and method comparison.

## Out of scope / not intended
* Any clinical use: diagnosis, triage, treatment or screening decisions for real patients.
* Populations or measurement settings different from the training datasets.

## Data
UCI Cleveland (303 patients, current angiographic CAD), Framingham (4,240 records, 10-year CHD),
CDC BRFSS 2015 (253,680 survey responses, self-reported CHD/MI). All public and de-identified.
Outcome definitions differ across datasets, so models are trained and reported per dataset.

## Metrics
Accuracy, F1, AUC, ECE, Brier; conformal coverage, set size, deferral rate, selective accuracy,
AURC; subgroup coverage by sex and age; coverage under cross-dataset shift.
**Results:** fill in from the paper after running the experiments.

## Limitations
* Coverage is marginal (on average over patients), not guaranteed per patient, per class (unless
  Mondrian) or per demographic subgroup, and requires exchangeability between calibration and
  deployment data. It can fail under site, time or population shift.
* Small datasets (Cleveland) give coarse thresholds and variable coverage.
* BRFSS labels are self-reported; Framingham reflects one historical cohort; none is a
  contemporary multi-centre clinical sample.
* SHAP shows model attributions, not causes, and does not certify reliability.
* No fairness guarantee. Subgroup coverage is only audited for sex and age.

## Ethical considerations
Deferral shifts workload to clinicians, and the right alpha depends on the cost of missed cases
versus extra reviews; this must be set with clinical stakeholders. Prospective validation,
local recalibration and review by clinicians are required before any real-world deployment.
