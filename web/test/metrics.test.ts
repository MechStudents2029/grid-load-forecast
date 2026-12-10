import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  MODELS, coverage, hotDays, hotIndices, lowerBound, mae, mape, mapeAt, meanWidth, niceTicks, parseTs, type DemoData,
} from "../src/metrics";

const read = (p: string) => readFileSync(new URL(p, import.meta.url), "utf8");
const demo = JSON.parse(read("../public/day3_demo_forecasts.json")) as DemoData;
const res = JSON.parse(read("../public/day3_sequence.json"));
const BAND = res.bands_lead1d["conformal on mean(GBM, sequence)"];

describe("public data is the committed results", () => {
  it("web/public copies are byte-identical to results/", () => {
    for (const f of ["day3_demo_forecasts.json", "day3_sequence.json"])
      expect(read(`../public/${f}`)).toBe(read(`../../results/${f}`));
  });
  it("covers every test hour", () => {
    expect(demo.ts_local.length).toBe(res.test_hours);
    for (const k of ["actual", "gbm", "sequence", "ensemble", "band_lo", "band_hi", "temp_f", "hot_day"] as const)
      expect(demo[k].length).toBe(res.test_hours);
  });
});

describe("TS metrics reproduce the Python results", () => {
  for (const m of MODELS) {
    const r = res.overall[m.resultsKey];
    it(`${m.label}: MAPE ${r["MAPE_%"]}%, MAE ${r.MAE_MW} MW, hot-day MAPE ${r["hot_day_MAPE_%"]}%`, () => {
      expect(mape(demo.actual, demo[m.key])).toBeCloseTo(r["MAPE_%"], 2);
      expect(Math.abs(mae(demo.actual, demo[m.key]) - r.MAE_MW)).toBeLessThan(0.06);
      expect(Math.abs(mapeAt(demo.actual, demo[m.key], hotIndices(demo)) - r["hot_day_MAPE_%"])).toBeLessThan(0.006);
    });
  }
  it(`80% band coverage ${BAND["coverage_%"]}% (hot days ${BAND["hot_day_coverage_%"]}%), width ${BAND.mean_width_MW} MW`, () => {
    expect(Math.abs(coverage(demo.actual, demo.band_lo, demo.band_hi) - BAND["coverage_%"])).toBeLessThan(0.06);
    expect(Math.abs(meanWidth(demo.band_lo, demo.band_hi) - BAND.mean_width_MW)).toBeLessThan(0.06);
    const hot = hotIndices(demo);
    const inHot = hot.filter((i) => demo.actual[i]! >= demo.band_lo[i]! && demo.actual[i]! <= demo.band_hi[i]!).length;
    expect(Math.abs((100 * inHot) / hot.length - BAND["hot_day_coverage_%"])).toBeLessThan(0.06);
  });
  it("by-month MAPE matches results.by_month", () => {
    for (const [mo, row] of Object.entries<Record<string, number>>(res.by_month)) {
      const idx = demo.ts_local.flatMap((s, i) => (s.startsWith(mo) ? [i] : []));
      for (const m of MODELS) expect(Math.abs(mapeAt(demo.actual, demo[m.key], idx) - row[m.resultsKey]!)).toBeLessThan(0.006);
    }
  });
  it(`${res.test_hot_days_max_ge_90F} hot days, each a full local day with max temp >= threshold`, () => {
    const hd = hotDays(demo);
    expect(hd.length).toBe(res.test_hot_days_max_ge_90F);
    for (const h of hd) {
      expect(h.maxTemp).toBeGreaterThanOrEqual(demo.hot_day_threshold_F);
      expect(h.i1 - h.i0).toBeGreaterThanOrEqual(23);
    }
  });
});

describe("helpers", () => {
  it("parses NY offsets including DST", () => {
    expect(parseTs("2025-12-01T00:00-0500")).toBe(Date.UTC(2025, 11, 1, 5));
    expect(parseTs("2026-07-01T12:00-0400")).toBe(Date.UTC(2026, 6, 1, 16));
  });
  it("timestamps are strictly hourly in UTC across both DST transitions", () => {
    const t = demo.ts_local.map(parseTs);
    for (let i = 1; i < t.length; i++) expect(t[i]! - t[i - 1]!).toBe(3600_000);
  });
  it("metric basics", () => {
    expect(mape([100, 200], [110, 180])).toBeCloseTo(10);
    expect(mae([100, 200], [110, 180])).toBeCloseTo(15);
    expect(coverage([1, 5, 9], [0, 0, 0], [4, 6, 8])).toBeCloseTo(200 / 3);
    expect(meanWidth([0, 2], [4, 4])).toBe(3);
    expect(mape([1, 2, 3], [1, 2, 3], 2, 2)).toBeNaN();
  });
  it("lowerBound and niceTicks", () => {
    expect(lowerBound([1, 3, 5], 3)).toBe(1);
    expect(lowerBound([1, 3, 5], 6)).toBe(3);
    expect(niceTicks(4000, 10000, 6)).toEqual([4000, 5000, 6000, 7000, 8000, 9000, 10000]);
  });
});
