"use client";
import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getDashboard, getResults, getShift } from "@/lib/api";
import { useDatasets } from "@/lib/hooks";
import type { Rec, SweepRow, Variant } from "@/lib/types";
import { ApiGate, Segmented, Table, num, pct } from "@/components/ui";

const MODEL_NAMES: Record<string, string> = { lr: "Logistic Reg.", svm: "SVM", rf: "Random Forest", xgb: "XGBoost", lgbm: "LightGBM", voting: "Soft voting", stacking: "Stacking (proposed)" };
const METHOD_NAMES: Record<string, string> = { platt: "Platt scaling", isotonic: "Isotonic reg.", disagreement: "Ensemble disagreement", icp: "Stacking + conformal" };
const GROUPS: Record<string, string> = { female: "Female", male: "Male", age_lt: "Younger", age_ge: "Older" };
const pm = (r: Rec, k: string, d = 3) => `${num(r[`${k}_mean`], d)} ± ${num(r[`${k}_std`], d)}`;

function SweepChart({ rows }: { rows: { alpha: number; coverage: number; defer: number; acc: number | null; target: number }[] }) {
  return (
    <div className="h-[260px]">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ left: -10, right: 10, top: 5 }}>
          <CartesianGrid stroke="#1a2740" />
          <XAxis dataKey="alpha" stroke="#64748b" fontSize={11} label={{ value: "alpha (miscoverage level)", position: "insideBottom", offset: -2, fill: "#64748b", fontSize: 11 }} />
          <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
          <Tooltip contentStyle={{ background: "#0a1222", border: "1px solid #1a2740", fontSize: 12 }} formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
          <Legend wrapperStyle={{ fontSize: 11, paddingTop: 12 }} />
          <Line dataKey="target" name="Target coverage" stroke="#64748b" strokeDasharray="4 4" dot={false} />
          <Line dataKey="coverage" name="Empirical coverage" stroke="#2dd4bf" dot={false} />
          <Line dataKey="defer" name="Referred to clinician" stroke="#f5b83d" dot={false} />
          <Line dataKey="acc" name="Accuracy on decided" stroke="#a78bfa" dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function Results() {
  const { datasets, error, loading } = useDatasets();
  const [ds, setDs] = useState("");
  const [variant, setVariant] = useState<Variant>("marginal");
  const [res, setRes] = useState<Rec | null>(null);
  const [dash, setDash] = useState<Record<Variant, SweepRow[]> | null>(null);
  const [shift, setShift] = useState<Rec | null>(null);
  useEffect(() => { if (datasets.length && !ds) setDs(datasets[0].id); }, [datasets, ds]);
  useEffect(() => { getShift().then(setShift).catch(() => setShift(null)); }, []);
  useEffect(() => {
    if (!ds) return;
    setRes(null); setDash(null);
    getResults(ds).then(setRes).catch(() => setRes({ available: false }));
    getDashboard(ds).then((d) => setDash(d.sweep)).catch(() => undefined);
  }, [ds]);

  const live = dash?.[variant].map((r) => ({ alpha: r.alpha, coverage: r.coverage, defer: r.defer_rate, acc: r.sel_acc, target: r.target })) ?? [];
  const multi = (res?.sweep as Rec[] | undefined)?.filter((r) => r.variant === variant).map((r) => ({ alpha: r.alpha, coverage: r.coverage, defer: r.defer_rate, acc: r.sel_acc, target: 1 - r.alpha })) ?? [];
  const at = (rows: Rec[] | undefined, a: number) => (rows ?? []).filter((r) => Math.abs(r.alpha - a) < 1e-9);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="mb-1 text-3xl font-bold">Results</h1>
        <p className="text-sm text-slate-400">Everything here is computed from the trained model and the experiment runs on the real datasets.</p>
      </div>
      <ApiGate error={error} loading={loading} />
      {datasets.length > 0 && (
        <>
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex gap-2">
              {datasets.map((d) => (
                <button key={d.id} onClick={() => setDs(d.id)} className={`btn ${ds === d.id ? "btn-primary" : ""}`}>{d.name}</button>
              ))}
            </div>
            <Segmented value={variant} onChange={setVariant} options={[["marginal", "Standard calibration"], ["mondrian", "Per-class calibration"]]} />
          </div>

          <section className="card">
            <h2 className="font-semibold">Coverage and referrals across confidence levels (single held-out split, live model)</h2>
            <p className="mb-2 text-xs text-slate-400">
              {dash ? "Empirical coverage should track the dashed target line. Tighter alpha means more referrals but higher accuracy on decided cases." : "Loading…"}
            </p>
            <SweepChart rows={live} />
          </section>

          {res && !res.available && (
            <section className="card border-risk-unsure/40 text-sm">
              <div className="font-semibold text-risk-unsure">Experiment results not found for this dataset</div>
              <div className="mt-1 text-slate-300">Run <code className="rounded bg-ink-700 px-1.5 py-0.5">{res.hint ?? `python scripts/run_experiment.py --dataset ${ds}`}</code> and refresh.</div>
            </section>
          )}

          {res?.available && (
            <>
              <section className="card">
                <h2 className="mb-2 font-semibold">Predictive performance ({res.n_seeds} seeds, mean ± std)</h2>
                <Table cols={["Model", "Accuracy", "F1", "AUC", "ECE"]}
                  rows={(res.predictive as Rec[]).map((r) => [MODEL_NAMES[r.model] ?? r.model, pm(r, "acc"), pm(r, "f1"), pm(r, "auc"), pm(r, "ece")])} />
              </section>

              {multi.length > 0 && (
                <section className="card">
                  <h2 className="font-semibold">Multi-seed deferral trade-off (stacking + conformal)</h2>
                  <SweepChart rows={multi} />
                </section>
              )}

              <section className="grid gap-6 lg:grid-cols-2">
                <div className="card">
                  <h2 className="mb-2 font-semibold">Conformal results (stacking)</h2>
                  <Table cols={["alpha", "Calibration", "Coverage", "Set size", "Referred", "Acc. decided", "Cov. disease"]}
                    rows={((res.conformal ?? []) as Rec[]).map((r) => [r.alpha, r.variant === "mondrian" ? "Per-class" : "Standard", pct(r.coverage), num(r.set_size, 2), pct(r.defer_rate), pct(r.sel_acc), pct(r.cov_y1)])} />
                </div>
                <div className="card">
                  <h2 className="mb-1 font-semibold">Conformal vs other uncertainty methods (alpha = 0.05)</h2>
                  <p className="mb-2 text-xs text-slate-400">Selective accuracy is at a matched referral rate. Monotone calibrators rank patients like the raw probability, so the conformal advantage is the coverage guarantee, not the ranking.</p>
                  <Table cols={["Method", "Coverage (nominal)", "Referred", "Acc. (matched)", "AURC"]}
                    rows={at(res.uq, 0.05).map((r) => [METHOD_NAMES[r.method] ?? r.method, pct(r.coverage), pct(r.defer_rate), pct(r.sel_acc_matched), num(r.aurc, 4)])} />
                </div>
              </section>

              {res.subgroup && (
                <section className="card">
                  <h2 className="mb-2 font-semibold">Subgroup coverage (alpha = 0.05)</h2>
                  <Table cols={["Subgroup", "Calibration", "n (test)", "Coverage", "Referred"]}
                    rows={at(res.subgroup, 0.05).map((r) => [GROUPS[r.group] ?? r.group, r.variant === "mondrian" ? "Per-class" : "Standard", Math.round(r.n), pct(r.coverage), pct(r.defer_rate)])} />
                </section>
              )}

              {res.shap && (
                <section className="card">
                  <h2 className="mb-2 font-semibold">Most influential features (consensus SHAP)</h2>
                  <ul className="space-y-1.5">
                    {(res.shap as Rec[]).map((s) => (
                      <li key={s.feature} className="flex items-center gap-3 text-xs">
                        <span className="w-64 shrink-0 truncate text-slate-300">{s.label}</span>
                        <div className="h-2 flex-1 rounded bg-ink-700"><div className="h-2 rounded bg-accent" style={{ width: `${Math.min(100, (s.importance / (res.shap[0].importance || 1)) * 100)}%` }} /></div>
                        <span className="w-12 text-right text-slate-400">{(s.importance * 100).toFixed(1)}%</span>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
            </>
          )}

          <section className="card">
            <h2 className="mb-1 font-semibold">Cross-dataset distribution shift</h2>
            <p className="mb-2 text-xs text-slate-400">Model trained and calibrated on the source, evaluated on the target without recalibration. Outcome definitions also differ between datasets.</p>
            {shift?.available
              ? <Table cols={["Schema", "Source → Target", "AUC (target)", "Coverage (source)", "Coverage (target)", "Referred (target)"]}
                  rows={(shift.rows as Rec[]).map((r) => [r.schema, `${r.source} → ${r.target}`, num(r.auc_tgt), pct(r.cov_src), pct(r.cov_tgt), pct(r.defer_tgt)])} />
              : <div className="text-sm text-slate-400">Not available yet. Run <code className="rounded bg-ink-700 px-1.5 py-0.5">python scripts/run_shift.py</code> after all three datasets are in place.</div>}
          </section>
        </>
      )}
    </div>
  );
}
