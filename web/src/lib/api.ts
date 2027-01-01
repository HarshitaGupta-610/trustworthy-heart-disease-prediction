import type { CohortPoint, Dataset, Feature, Prediction, Rec, SweepRow, Variant } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, { cache: "no-store", ...init });
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const b = await r.json();
      msg = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail);
    } catch { /* keep status text */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}
const qs = (o: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(o).map(([k, v]) => [k, String(v)])).toString();

export const getDatasets = () => j<Dataset[]>("/api/datasets");
export const getSchema = (dataset: string) =>
  j<{ features: Feature[] }>(`/api/schema?${qs({ dataset })}`).then((r) => r.features);
export const getSample = (dataset: string, seed: number) =>
  j<{ index: number; values: Record<string, number>; true_label: number }>(`/api/sample?${qs({ dataset, seed })}`);
export const getCohort = (dataset: string, n: number, seed = 0) =>
  j<{ n: number; points: CohortPoint[] }>(`/api/cohort?${qs({ dataset, n, seed })}`);
export const getDashboard = (dataset: string) =>
  j<{ n_cal: number; n_test: number; sweep: Record<Variant, SweepRow[]> }>(`/api/dashboard?${qs({ dataset })}`);
export const getResults = (dataset: string) => j<Rec>(`/api/results?${qs({ dataset })}`);
export const getShift = () => j<Rec>("/api/shift");
export const predict = (body: { dataset: string; alpha: number; variant: Variant; values: Record<string, number> }) =>
  j<Prediction>("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
export const streamUrl = (p: { dataset: string; alpha: number; variant: Variant; n: number; seed: number; delay_ms: number }) =>
  `${API}/api/stream?${qs(p)}`;
