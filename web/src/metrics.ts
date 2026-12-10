// Pure metric helpers shared by the demo UI and the vitest suite.
// Everything here recomputes from the committed forecast export; no numbers are hard-coded.

export interface DemoData {
  description: string;
  units: { load: string; temp_f: string };
  hot_day_threshold_F: number;
  ts_local: string[];
  actual: number[];
  gbm: number[];
  sequence: number[];
  ensemble: number[];
  band_lo: number[];
  band_hi: number[];
  temp_f: number[];
  hot_day: (boolean | number)[];
}

export type ModelKey = "gbm" | "sequence" | "ensemble";

export const MODELS: { key: ModelKey; label: string; resultsKey: string }[] = [
  { key: "gbm", label: "Gradient boosting", resultsKey: "gbm [lead 1d]" },
  { key: "sequence", label: "Sequence MLP", resultsKey: "sequence_mlp [lead 1d]" },
  { key: "ensemble", label: "Ensemble (mean)", resultsKey: "mean(gbm, sequence) [lead 1d]" },
];

/** "2025-12-01T00:00-0500" -> epoch ms (adds the colon some engines need in the offset). */
export function parseTs(ts: string): number {
  const fixed = ts.replace(/([+-]\d{2})(\d{2})$/, "$1:$2");
  const t = Date.parse(fixed);
  if (Number.isNaN(t)) throw new Error(`bad timestamp ${ts}`);
  return t;
}

/** Local wall-clock date "YYYY-MM-DD" straight from the string (no TZ conversion). */
export const localDate = (ts: string): string => ts.slice(0, 10);

function range(n: number, i0 = 0, i1 = n): [number, number] {
  return [Math.max(0, i0), Math.min(n, i1)];
}

/** Mean absolute percentage error in %, over [i0, i1). */
export function mape(y: ArrayLike<number>, f: ArrayLike<number>, i0?: number, i1?: number): number {
  const [a, b] = range(y.length, i0, i1);
  let s = 0;
  for (let i = a; i < b; i++) s += Math.abs(y[i]! - f[i]!) / Math.abs(y[i]!);
  return b > a ? (100 * s) / (b - a) : NaN;
}

/** Mean absolute error in MW, over [i0, i1). */
export function mae(y: ArrayLike<number>, f: ArrayLike<number>, i0?: number, i1?: number): number {
  const [a, b] = range(y.length, i0, i1);
  let s = 0;
  for (let i = a; i < b; i++) s += Math.abs(y[i]! - f[i]!);
  return b > a ? s / (b - a) : NaN;
}

/** % of hours whose actual falls inside [lo, hi]. */
export function coverage(y: ArrayLike<number>, lo: ArrayLike<number>, hi: ArrayLike<number>, i0?: number, i1?: number): number {
  const [a, b] = range(y.length, i0, i1);
  let k = 0;
  for (let i = a; i < b; i++) if (y[i]! >= lo[i]! && y[i]! <= hi[i]!) k++;
  return b > a ? (100 * k) / (b - a) : NaN;
}

export function meanWidth(lo: ArrayLike<number>, hi: ArrayLike<number>, i0?: number, i1?: number): number {
  const [a, b] = range(lo.length, i0, i1);
  let s = 0;
  for (let i = a; i < b; i++) s += hi[i]! - lo[i]!;
  return b > a ? s / (b - a) : NaN;
}

/** Indices where the hot-day flag is set. */
export function hotIndices(d: DemoData): number[] {
  const out: number[] = [];
  d.hot_day.forEach((h, i) => { if (h) out.push(i); });
  return out;
}

/** MAPE restricted to an index subset. */
export function mapeAt(y: ArrayLike<number>, f: ArrayLike<number>, idx: number[]): number {
  let s = 0;
  for (const i of idx) s += Math.abs(y[i]! - f[i]!) / Math.abs(y[i]!);
  return idx.length ? (100 * s) / idx.length : NaN;
}

export interface HotDay { date: string; i0: number; i1: number; maxTemp: number; peakLoad: number }

/** Contiguous runs of hot-day hours grouped by local date (i1 exclusive). */
export function hotDays(d: DemoData): HotDay[] {
  const out: HotDay[] = [];
  for (let i = 0; i < d.ts_local.length; i++) {
    if (!d.hot_day[i]) continue;
    const date = localDate(d.ts_local[i]!);
    let last = out[out.length - 1];
    if (!last || last.date !== date) {
      last = { date, i0: i, i1: i + 1, maxTemp: -Infinity, peakLoad: -Infinity };
      out.push(last);
    }
    last.i1 = i + 1;
    last.maxTemp = Math.max(last.maxTemp, d.temp_f[i]!);
    last.peakLoad = Math.max(last.peakLoad, d.actual[i]!);
  }
  return out;
}

/** First index with t[i] >= x (t sorted ascending). */
export function lowerBound(t: ArrayLike<number>, x: number): number {
  let lo = 0, hi = t.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (t[m]! < x) lo = m + 1; else hi = m; }
  return lo;
}

/** Nice axis ticks between a and b. */
export function niceTicks(a: number, b: number, n = 5): number[] {
  const span = b - a;
  if (!(span > 0)) return [a];
  const raw = span / n, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p;
  const out: number[] = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
