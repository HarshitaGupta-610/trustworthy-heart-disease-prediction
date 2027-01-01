export default function About() {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <h1 className="text-3xl font-bold">About this system</h1>
      <div className="card space-y-3 text-sm leading-relaxed text-slate-300">
        <p><b className="text-white">Model.</b> Random Forest, XGBoost and LightGBM are stacked with a logistic-regression meta-learner using
          out-of-fold predictions. Preprocessing and resampling happen inside cross-validation folds, so no information leaks from validation or test data.</p>
        <p><b className="text-white">Uncertainty.</b> Split conformal prediction converts the stacked probability into a prediction set that contains
          the true class with probability at least 1 &minus; &alpha; <i>on average over patients</i>, provided new patients resemble the calibration data.
          A set containing both classes means &ldquo;refer to a clinician&rdquo;.</p>
        <p><b className="text-white">Explanations.</b> Consensus TreeSHAP over the three base learners shows which features raise or lower risk for each patient.
          It explains the model, not causes.</p>
      </div>
      <div className="card space-y-2 text-sm text-slate-300">
        <div className="font-semibold text-risk-unsure">Limits you should know</div>
        <ul className="list-disc space-y-1 pl-5">
          <li>Coverage is marginal. It does not hold for every patient, class or subgroup, and can fail under distribution shift.</li>
          <li>The live page replays held-out test patients through the live model. It is not monitoring of real patients.</li>
          <li>Datasets are public and retrospective, and their outcome definitions differ (angiography, 10-year CHD, self-report).</li>
          <li>Not a medical device. Clinical use would need prospective validation, local recalibration and clinician review.</li>
        </ul>
      </div>
    </div>
  );
}
