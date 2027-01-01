"use client";
import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { getCohort, getSample, getSchema, predict } from "@/lib/api";
import { useDatasets } from "@/lib/hooks";
import type { CohortPoint, Feature, Prediction, Variant } from "@/lib/types";
import { ApiGate, Gauge, Segmented, STATUS_STYLE, ShapBars } from "@/components/ui";

const CohortCanvas = dynamic(() => import("@/components/Scene3D").then((m) => m.CohortCanvas), { ssr: false });

export default function PredictPage() {
  const { datasets, error, loading } = useDatasets();
  const [ds, setDs] = useState("");
  const [features, setFeatures] = useState<Feature[]>([]);
  const [values, setValues] = useState<Record<string, number>>({});
  const [alpha, setAlpha] = useState(0.05);
  const [variant, setVariant] = useState<Variant>("marginal");
  const [pred, setPred] = useState<Prediction | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [points, setPoints] = useState<CohortPoint[]>([]);
  const [states, setStates] = useState<Uint8Array>(new Uint8Array(0));
  const [sample, setSample] = useState<{ true_label: number } | null>(null);
  const [revealed, setRevealed] = useState(false);
  const seed = useRef(0);

  useEffect(() => { if (datasets.length && !ds) setDs(datasets[0].id); }, [datasets, ds]);

  useEffect(() => {
    if (!ds) return;
    setPred(null); setSample(null); setErr(null);
    getSchema(ds)
      .then((fs) => { setFeatures(fs); setValues(Object.fromEntries(fs.map((f) => [f.name, f.default]))); })
      .catch((e) => setErr(e.message));
    getCohort(ds, 500, 0)
      .then((c) => { setPoints(c.points); setStates(Uint8Array.from(c.points.map((p) => (p.truth === 1 ? 2 : 1)))); })
      .catch(() => undefined);
  }, [ds]);

  // live inference: re-predict 300 ms after any input changes
  useEffect(() => {
    if (!ds || !features.length || !Object.keys(values).length) return;
    const t = setTimeout(() => {
      predict({ dataset: ds, alpha, variant, values })
        .then((p) => { setPred(p); setErr(null); })
        .catch((e) => setErr(e.message));
    }, 300);
    return () => clearTimeout(t);
  }, [ds, features, values, alpha, variant]);

  async function loadSample() {
    seed.current += 1;
    try {
      const s = await getSample(ds, seed.current);
      setValues((v) => ({ ...v, ...s.values }));
      setSample({ true_label: s.true_label });
      setRevealed(false);
    } catch (e) { setErr((e as Error).message); }
  }

  const setVal = (name: string, v: number) => setValues((o) => ({ ...o, [name]: v }));
  const st = pred ? STATUS_STYLE[pred.status] : null;

  return (
    <div>
      <h1 className="mb-1 text-3xl font-bold">Patient risk with confidence</h1>
      <p className="mb-5 text-sm text-slate-400">Change any value and the live model re-evaluates instantly.</p>
      <ApiGate error={error} loading={loading} />
      {datasets.length > 0 && (
        <div className="grid gap-5 lg:grid-cols-[1.1fr_1fr]">
          <div className="space-y-4">
            <div className="card grid gap-4 md:grid-cols-3">
              <div>
                <label className="label">Dataset / model</label>
                <select className="field" value={ds} onChange={(e) => setDs(e.target.value)}>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </div>
              <div>
                <label className="label">Confidence level: {((1 - alpha) * 100).toFixed(0)}%</label>
                <input type="range" min={0.01} max={0.2} step={0.01} value={alpha} className="w-full accent-teal-400"
                  onChange={(e) => setAlpha(Number(e.target.value))} />
                <div className="text-[11px] text-slate-500">alpha = {alpha.toFixed(2)}. Higher confidence means more referrals.</div>
              </div>
              <div>
                <label className="label">Calibration</label>
                <Segmented value={variant} onChange={setVariant} options={[["marginal", "Standard"], ["mondrian", "Per-class"]]} />
              </div>
            </div>

            <div className="card">
              <div className="mb-3 flex items-center justify-between">
                <div className="font-semibold">Patient values</div>
                <button className="btn" onClick={loadSample}>Load a real held-out patient</button>
              </div>
              <div className="grid gap-3 md:grid-cols-2">
                {features.map((f) => (
                  <div key={f.name}>
                    <label className="label">{f.label}</label>
                    {f.type === "number" ? (
                      <input className="field" type="number" step="any" min={f.min} max={f.max} value={values[f.name] ?? ""}
                        onChange={(e) => { const v = Number(e.target.value); if (!Number.isNaN(v) && e.target.value !== "") setVal(f.name, v); }} />
                    ) : (
                      <select className="field" value={values[f.name]} onChange={(e) => setVal(f.name, Number(e.target.value))}>
                        {f.options!.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
                      </select>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="space-y-4 lg:sticky lg:top-20 lg:self-start">
            {err && <div className="card border-risk-high/40 text-sm text-risk-high">{err}</div>}
            {pred && st && (
              <div className={`card border ${st.cls}`}>
                <div className="text-lg font-semibold">{st.text}</div>
                <div className="mt-3 flex flex-wrap items-center gap-4">
                  <Gauge value={pred.probability} color={st.dot} />
                  <div className="space-y-2 text-sm text-slate-300">
                    <div>Prediction set:{" "}
                      {pred.set.length === 0 && <span className="chip border-white/20">empty</span>}
                      {pred.set.map((c) => <span key={c} className="chip ml-1 border-white/25">{c ? "High risk" : "Low risk"}</span>)}
                    </div>
                    <div className="text-xs text-slate-400">Contains the true class with at least {((1 - alpha) * 100).toFixed(0)}% probability on average, if this patient resembles the calibration data.</div>
                    {pred.status === "uncertain" && <div className="text-xs text-risk-unsure">{pred.message}</div>}
                  </div>
                </div>
                {sample && (
                  <div className="mt-3 border-t border-white/10 pt-3 text-xs text-slate-300">
                    {revealed
                      ? <>True outcome in the dataset: <b>{sample.true_label ? "heart disease" : "no heart disease"}</b></>
                      : <button className="underline" onClick={() => setRevealed(true)}>Reveal true outcome of this held-out patient</button>}
                  </div>
                )}
              </div>
            )}
            {pred && (
              <div className="card">
                <div className="mb-2 font-semibold">Why? Top drivers (consensus SHAP)</div>
                <ShapBars drivers={pred.drivers} />
              </div>
            )}
            <div className="card">
              <div className="mb-2 flex items-center justify-between">
                <div className="font-semibold">Where this patient sits</div>
                <div className="flex items-center gap-3 text-[11px] text-slate-400">
                  <span><i className="mr-1 inline-block h-2 w-2 rounded-full bg-risk-low" />no disease</span>
                  <span><i className="mr-1 inline-block h-2 w-2 rounded-full bg-risk-high" />disease</span>
                </div>
              </div>
              <div className="h-[300px]">
                <CohortCanvas points={points} states={states} patient={pred ? { xyz: pred.xyz, status: pred.status } : null} />
              </div>
              <p className="mt-1 text-[11px] text-slate-500">500 held-out patients coloured by their true outcome, projected to 3D (PCA of the model&apos;s features). Drag to rotate. The ringed marker is your patient.</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
