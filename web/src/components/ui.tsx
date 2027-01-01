"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import React from "react";
import type { Driver, Status } from "@/lib/types";

const LINKS = [["/", "Home"], ["/predict", "Predict"], ["/live", "Live evaluation"], ["/results", "Results"], ["/about", "About"]];

export function Nav() {
  const path = usePathname();
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-ink-950/80 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-3">
        <Link href="/" className="flex items-center gap-2 font-semibold">
          <span className="inline-block h-2.5 w-2.5 animate-pulse rounded-full bg-risk-high" />
          Trustworthy<span className="text-accent">Heart</span>
        </Link>
        <nav className="flex gap-1 text-sm">
          {LINKS.map(([href, label]) => (
            <Link key={href} href={href}
              className={`rounded-lg px-3 py-1.5 transition ${path === href ? "bg-white/10 text-white" : "text-slate-400 hover:text-white"}`}>
              {label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}

export const Footer = () => (
  <footer className="mx-auto mt-16 max-w-7xl px-5 pb-10 text-xs text-slate-500">
    Research prototype built on public datasets. Not a medical device. Do not use for diagnosis or treatment decisions.
  </footer>
);

export function ApiGate({ error, loading }: { error: string | null; loading: boolean }) {
  if (loading) return <div className="card text-sm text-slate-400">Connecting to the model API…</div>;
  if (!error) return null;
  return (
    <div className="card border-risk-unsure/40 text-sm">
      <div className="mb-1 font-semibold text-risk-unsure">API not ready</div>
      <div className="text-slate-300">{error}</div>
    </div>
  );
}

export const STATUS_STYLE: Record<Status, { text: string; cls: string; dot: string }> = {
  confident_high: { text: "Confident: HIGH risk", cls: "border-risk-high/50 bg-risk-high/10 text-risk-high", dot: "#ef4a4a" },
  confident_low: { text: "Confident: LOW risk", cls: "border-risk-low/50 bg-risk-low/10 text-risk-low", dot: "#2fb67c" },
  uncertain: { text: "Uncertain: refer to clinician", cls: "border-risk-unsure/50 bg-risk-unsure/10 text-risk-unsure", dot: "#f5b83d" },
};

export function Gauge({ value, color }: { value: number; color: string }) {
  const v = Math.max(0, Math.min(1, value));
  return (
    <svg viewBox="0 0 200 118" className="w-full max-w-[260px]" role="img" aria-label={`Model probability ${(v * 100).toFixed(0)} percent`}>
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#1a2740" strokeWidth="14" strokeLinecap="round" />
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke={color} strokeWidth="14" strokeLinecap="round"
        pathLength={100} strokeDasharray={`${v * 100} 100`} style={{ transition: "stroke-dasharray .5s ease" }} />
      <text x="100" y="90" textAnchor="middle" fill="#e6edf7" fontSize="30" fontWeight="600">{(v * 100).toFixed(0)}%</text>
      <text x="100" y="110" textAnchor="middle" fill="#8b9ab3" fontSize="10">model probability of disease</text>
    </svg>
  );
}

export function ShapBars({ drivers }: { drivers: Driver[] }) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.contribution)), 1e-9);
  return (
    <ul className="space-y-2">
      {drivers.map((d) => {
        const w = (Math.abs(d.contribution) / max) * 50;
        const up = d.contribution > 0;
        return (
          <li key={d.feature} className="text-xs">
            <div className="mb-0.5 flex justify-between text-slate-300">
              <span>{d.label}{d.value !== null && <span className="text-slate-500"> = {Number.isInteger(d.value) ? d.value : d.value.toFixed(1)}</span>}</span>
              <span className={up ? "text-risk-high" : "text-risk-low"}>{up ? "raises" : "lowers"} risk</span>
            </div>
            <div className="relative h-2 rounded bg-ink-700">
              <div className="absolute left-1/2 top-0 h-2 w-px bg-white/30" />
              <div className="absolute top-0 h-2 rounded transition-all"
                style={{ width: `${w}%`, left: up ? "50%" : `${50 - w}%`, background: up ? "#ef4a4a" : "#2fb67c" }} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export function Stat({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: string }) {
  return (
    <div className="card !p-4">
      <div className="text-[11px] uppercase tracking-wide text-slate-400">{label}</div>
      <div className="mt-1 text-2xl font-semibold" style={tone ? { color: tone } : undefined}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function Table({ cols, rows }: { cols: string[]; rows: (string | number)[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full">
        <thead><tr className="border-b border-white/10">{cols.map((c) => <th key={c} className="th">{c}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-white/5 last:border-0">
              {r.map((c, j) => <td key={j} className={`td ${j === 0 ? "font-medium" : ""}`}>{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(d)}%`);
export const num = (v: number | null | undefined, d = 3) => (v === null || v === undefined ? "–" : v.toFixed(d));

export function Segmented<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: [T, string][] }) {
  return (
    <div className="inline-flex rounded-lg border border-white/10 p-0.5">
      {options.map(([v, label]) => (
        <button key={v} onClick={() => onChange(v)}
          className={`rounded-md px-3 py-1 text-xs font-medium transition ${value === v ? "bg-accent text-ink-950" : "text-slate-300 hover:text-white"}`}>
          {label}
        </button>
      ))}
    </div>
  );
}
