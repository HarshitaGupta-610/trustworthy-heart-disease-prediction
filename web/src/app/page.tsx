"use client";
import dynamic from "next/dynamic";
import Link from "next/link";

const HeartHero = dynamic(() => import("@/components/Scene3D").then((m) => m.HeartHero), { ssr: false });

const STEPS = [
  ["1", "Stacked ensemble", "Random Forest, XGBoost and LightGBM each estimate risk; a logistic regression combines them."],
  ["2", "Conformal prediction", "A held-out calibration set turns the probability into a prediction set with a coverage guarantee."],
  ["3", "Refer when unsure", "If the set contains both classes, the case is flagged for a clinician instead of a forced guess."],
  ["4", "Explain", "Consensus SHAP shows which clinical features push the risk up or down."],
];

export default function Home() {
  return (
    <>
      <section className="grid items-center gap-6 lg:grid-cols-2">
        <div>
          <span className="chip border-accent/40 text-accent">Ensemble learning + conformal prediction</span>
          <h1 className="mt-4 text-4xl font-bold leading-tight md:text-5xl">
            Heart risk prediction that <span className="text-accent">knows when it is unsure</span>
          </h1>
          <p className="mt-4 max-w-xl text-slate-300">
            Most models answer &ldquo;high risk&rdquo; with no sense of reliability. This system returns a prediction set with a
            statistical coverage guarantee and refers uncertain patients to a clinician. It runs live on real, public heart-disease
            datasets.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link href="/predict" className="btn btn-primary">Try a patient</Link>
            <Link href="/live" className="btn">Watch live evaluation</Link>
            <Link href="/results" className="btn">See results</Link>
          </div>
        </div>
        <div className="h-[380px] md:h-[460px]"><HeartHero /></div>
      </section>

      <section className="mt-14">
        <h2 className="mb-4 text-xl font-semibold">How it works</h2>
        <div className="grid gap-4 md:grid-cols-4">
          {STEPS.map(([n, t, d]) => (
            <div key={n} className="card">
              <div className="mb-2 flex h-7 w-7 items-center justify-center rounded-full bg-accent/20 text-sm font-semibold text-accent">{n}</div>
              <div className="font-medium">{t}</div>
              <p className="mt-1 text-sm text-slate-400">{d}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mt-10 grid gap-4 md:grid-cols-3">
        {[
          ["UCI Cleveland", "303 patients, current coronary artery disease."],
          ["Framingham", "4,240 participants, 10-year incident CHD."],
          ["CDC BRFSS", "253,680 survey responses, self-reported CHD/heart attack."],
        ].map(([t, d]) => (
          <div key={t} className="card"><div className="font-medium">{t}</div><p className="mt-1 text-sm text-slate-400">{d}</p></div>
        ))}
      </section>
    </>
  );
}
