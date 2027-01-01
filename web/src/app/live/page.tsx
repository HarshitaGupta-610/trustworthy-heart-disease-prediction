"use client";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getCohort, streamUrl } from "@/lib/api";
import { useDatasets } from "@/lib/hooks";
import type { CohortPoint, LiveEvent, Running, Status, Variant } from "@/lib/types";
import { ApiGate, Segmented, Stat, STATUS_STYLE, pct } from "@/components/ui";

const CohortCanvas = dynamic(() => import("@/components/Scene3D").then((m) => m.CohortCanvas), { ssr: false });
const STATE: Record<Status, number> = { confident_low: 1, confident_high: 2, uncertain: 3 };
type Hist = { n: number; coverage: number; deferral: number; accuracy: number | null };

export default function Live() {
  const { datasets, error, loading } = useDatasets();
  const [ds, setDs] = useState("");
  const [alpha, setAlpha] = useState(0.05);
  const [variant, setVariant] = useState<Variant>("marginal");
  const [n, setN] = useState(300);
  const [delay, setDelay] = useState(80);
  const [points, setPoints] = useState<CohortPoint[]>([]);
  const statesRef = useRef<Uint8Array>(new Uint8Array(0));
  const [version, setVersion] = useState(0);
  const [running, setRunning] = useState<Running | null>(null);
  const [hist, setHist] = useState<Hist[]>([]);
  const [recent, setRecent] = useState<LiveEvent[]>([]);
  const [status, setStatus] = useState<"idle" | "running" | "done" | "error">("idle");
  const [msg, setMsg] = useState<string | null>(null);
  const es = useRef<EventSource | null>(null);

  const stop = useCallback(() => { es.current?.close(); es.current = null; }, []);
  const reset = useCallback((len: number) => {
    statesRef.current = new Uint8Array(len);
    setRunning(null); setHist([]); setRecent([]); setVersion((v) => v + 1);
  }, []);

  useEffect(() => { if (datasets.length && !ds) setDs(datasets[0].id); }, [datasets, ds]);
  useEffect(() => () => stop(), [stop]);

  useEffect(() => {
    if (!ds) return;
    stop(); setStatus("idle"); setMsg(null);
    getCohort(ds, n, 0).then((c) => { setPoints(c.points); reset(c.points.length); }).catch((e) => setMsg(e.message));
  }, [ds, n, stop, reset]);

  function start() {
    stop(); reset(points.length); setStatus("running"); setMsg(null);
    const source = new EventSource(streamUrl({ dataset: ds, alpha, variant, n, seed: 0, delay_ms: delay }));
    es.current = source;
    source.addEventListener("patient", (e) => {
      const d = JSON.parse((e as MessageEvent).data) as LiveEvent;
      statesRef.current[d.k] = STATE[d.status];
      setVersion((v) => v + 1);
      setRunning(d.running);
      setHist((h) => [...h, { n: d.running.n, coverage: d.running.coverage, deferral: d.running.defer_rate, accuracy: d.running.sel_acc }]);
      setRecent((r) => [d, ...r].slice(0, 8));
    });
    source.addEventListener("done", () => { setStatus("done"); stop(); });
    source.onerror = () => { setStatus("error"); setMsg("Lost connection to the API stream."); stop(); };
  }

  const target = 1 - alpha;
  return (
    <div>
      <h1 className="mb-1 text-3xl font-bold">Live evaluation on real dataset patients</h1>
      <p className="mb-5 text-sm text-slate-400">
        Held-out test patients are sent one by one through the live model. Each dot is a patient: grey = not yet evaluated,
        green/red = confident low/high risk, amber = referred to a clinician.
      </p>
      <ApiGate error={error} loading={loading} />
      {datasets.length > 0 && (
        <>
          <div className="card mb-5 grid items-end gap-4 md:grid-cols-6">
            <div className="md:col-span-2">
              <label className="label">Dataset</label>
              <select className="field" value={ds} onChange={(e) => setDs(e.target.value)} disabled={status === "running"}>
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </select>
            </div>
            <div>
              <label className="label">Confidence {((1 - alpha) * 100).toFixed(0)}%</label>
              <input type="range" min={0.01} max={0.2} step={0.01} value={alpha} className="w-full accent-teal-400"
                disabled={status === "running"} onChange={(e) => setAlpha(Number(e.target.value))} />
            </div>
            <div>
              <label className="label">Patients: {n}</label>
              <input type="range" min={50} max={1000} step={50} value={n} className="w-full accent-teal-400"
                disabled={status === "running"} onChange={(e) => setN(Number(e.target.value))} />
            </div>
            <div>
              <label className="label">Speed</label>
              <select className="field" value={delay} onChange={(e) => setDelay(Number(e.target.value))} disabled={status === "running"}>
                <option value={200}>Slow</option><option value={80}>Normal</option><option value={20}>Fast</option>
              </select>
            </div>
            <div className="flex gap-2">
              {status === "running"
                ? <button className="btn w-full" onClick={() => { stop(); setStatus("idle"); }}>Stop</button>
                : <button className="btn btn-primary w-full" onClick={start} disabled={!points.length}>{status === "done" ? "Run again" : "Start"}</button>}
            </div>
            <div className="md:col-span-6"><Segmented value={variant} onChange={setVariant} options={[["marginal", "Standard calibration"], ["mondrian", "Per-class calibration"]]} /></div>
          </div>
          {msg && <div className="card mb-4 border-risk-high/40 text-sm text-risk-high">{msg}</div>}

          <div className="grid gap-5 lg:grid-cols-[1.2fr_1fr]">
            <div className="card">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                <div className="font-semibold text-slate-200">
                  {running ? `${running.n} / ${points.length} patients evaluated` : `${points.length} patients ready`}
                  {status === "done" && <span className="ml-2 text-accent">complete</span>}
                </div>
                <div className="flex gap-3">
                  {(["confident_low", "confident_high", "uncertain"] as Status[]).map((s) => (
                    <span key={s}><i className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: STATUS_STYLE[s].dot }} />{s === "uncertain" ? "referred" : s === "confident_low" ? "low risk" : "high risk"}</span>
                  ))}
                </div>
              </div>
              <div className="h-[420px]"><CohortCanvas points={points} states={statesRef.current} version={version} /></div>
            </div>

            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <Stat label="Empirical coverage" value={pct(running?.coverage)} sub={`target ${pct(target, 0)}`}
                  tone={running && running.coverage >= target - 0.02 ? "#2fb67c" : running ? "#f5b83d" : undefined} />
                <Stat label="Referred to clinician" value={pct(running?.defer_rate)} />
                <Stat label="Accuracy on decided" value={pct(running?.sel_acc)} />
                <Stat label="Avg. set size" value={running ? running.set_size.toFixed(2) : "–"} />
              </div>
              <div className="card">
                <div className="mb-1 text-sm font-semibold">Running metrics</div>
                <div className="h-[190px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={hist} margin={{ left: -15, right: 8, top: 5, bottom: 0 }}>
                      <CartesianGrid stroke="#1a2740" />
                      <XAxis dataKey="n" stroke="#64748b" fontSize={11} />
                      <YAxis domain={[0, 1]} stroke="#64748b" fontSize={11} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                      <Tooltip contentStyle={{ background: "#0a1222", border: "1px solid #1a2740", fontSize: 12 }} formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <ReferenceLine y={target} stroke="#2dd4bf" strokeDasharray="4 4" />
                      <Line type="monotone" dataKey="coverage" name="Coverage" stroke="#2dd4bf" dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="deferral" name="Referred" stroke="#f5b83d" dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="accuracy" name="Acc. decided" stroke="#a78bfa" dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="card !p-3">
                <div className="mb-1 px-2 text-sm font-semibold">Latest patients</div>
                <ul className="divide-y divide-white/5 text-xs">
                  {recent.length === 0 && <li className="px-2 py-2 text-slate-500">Press Start to stream patients through the model.</li>}
                  {recent.map((r) => (
                    <li key={r.k} className="flex items-center justify-between px-2 py-1.5">
                      <span className="text-slate-400">#{r.index}</span>
                      <span>P(disease) {(r.p * 100).toFixed(0)}%</span>
                      <span style={{ color: STATUS_STYLE[r.status].dot }}>{r.status === "uncertain" ? "refer" : r.status === "confident_high" ? "high" : "low"}</span>
                      <span className="text-slate-400">truth: {r.truth ? "disease" : "none"}</span>
                      <span className={r.covered ? "text-risk-low" : "text-risk-high"}>{r.covered ? "covered" : "missed"}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
          <p className="mt-3 text-[11px] text-slate-500">This is a replay of the held-out test split through the live model, not monitoring of real patients. Coverage is expected to be near the target on average, with more variation for small n.</p>
        </>
      )}
    </div>
  );
}
