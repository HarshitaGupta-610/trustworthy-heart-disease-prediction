export type Dataset = {
  id: string; name: string; outcome: string; note: string; n_test: number;
  n_train: number | null; n_cal: number | null; positive_rate: number;
  n_features: number; has_results: boolean;
};
export type Feature = {
  name: string; label: string; type: "number" | "select"; min?: number; max?: number;
  default: number; options?: { value: number; label: string }[];
};
export type Status = "confident_high" | "confident_low" | "uncertain";
export type Driver = { feature: string; label: string; value: number | null; contribution: number; direction: string };
export type Prediction = {
  probability: number; set: number[]; status: Status; alpha: number; target_coverage: number;
  variant: string; message: string; reason: string | null; drivers: Driver[]; xyz: number[];
};
export type CohortPoint = { x: number; y: number; z: number; truth: number };
export type Running = { n: number; coverage: number; defer_rate: number; sel_acc: number | null; set_size: number };
export type LiveEvent = {
  k: number; index: number; p: number; set: number[]; truth: number; status: Status;
  covered: boolean; running: Running;
};
export type SweepRow = {
  alpha: number; target: number; coverage: number; set_size: number; singleton_rate: number;
  defer_rate: number; sel_acc: number | null; sel_gain: number | null; cov_y0: number; cov_y1: number;
};
export type Variant = "marginal" | "mondrian";
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Rec = Record<string, any>;
