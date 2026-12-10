import "./style.css";
import {
  MODELS, coverage, hotDays, lowerBound, mae, mape, mapeAt, meanWidth, niceTicks, parseTs, hotIndices,
  type DemoData, type ModelKey,
} from "./metrics";

interface Metric { "MAPE_%": number; MAE_MW: number; "hot_day_MAPE_%": number; "daily_peak_MAPE_%": number }
interface Band { "coverage_%": number; "hot_day_coverage_%": number; mean_width_MW: number; "mean_width_%_of_load": number }
interface Results {
  test: [string, string]; test_hours: number; test_hot_days_max_ge_90F: number;
  band: { "nominal_coverage_%": number; conformal_window_days: number };
  overall: Record<string, Metric>;
  bands_lead1d: Record<string, Band>;
  by_month: Record<string, Record<string, number>>;
}

const BAND_KEY = "conformal on mean(GBM, sequence)";
const HOUR = 3600_000, DAY = 24 * HOUR;
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (v: number, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DOW = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

// Wall-clock parts straight from "YYYY-MM-DDTHH:MM±hhmm" so labels stay in New York time whatever the viewer's zone.
function wall(ts: string) {
  const y = +ts.slice(0, 4), m = +ts.slice(5, 7), d = +ts.slice(8, 10), h = +ts.slice(11, 13);
  const dow = new Date(Date.UTC(y, m - 1, d)).getUTCDay();
  return { y, m, d, h, dow, tz: ts.endsWith("-0400") ? "EDT" : "EST" };
}

async function main() {
  const [data, res] = await Promise.all([
    fetch("./day3_demo_forecasts.json").then((r) => r.json() as Promise<DemoData>),
    fetch("./day3_sequence.json").then((r) => r.json() as Promise<Results>),
  ]);
  const n = data.ts_local.length;
  const t = Float64Array.from(data.ts_local, parseTs);
  const tMin = t[0]!, tMax = t[n - 1]! + HOUR;
  const hot = hotDays(data);
  const hotIdx = hotIndices(data);

  document.querySelectorAll(".thr").forEach((e) => (e.textContent = String(data.hot_day_threshold_F)));
  $("span").textContent = `${data.ts_local[0]!.slice(0, 10)} → ${data.ts_local[n - 1]!.slice(0, 10)} (${fmt(n)} hours, ${hot.length} hot days)`;

  // ---- headline cards (precomputed results; browser recompute shown as a check) ----
  const ov = res.overall, band = res.bands_lead1d[BAND_KEY]!;
  const cards: { k: string; v: string; n: string }[] = [
    ...MODELS.map((m) => ({
      k: `${m.label} MAPE`, v: `${ov[m.resultsKey]!["MAPE_%"].toFixed(2)}%`,
      n: `hot days ${ov[m.resultsKey]!["hot_day_MAPE_%"].toFixed(2)}% · MAE ${fmt(ov[m.resultsKey]!.MAE_MW, 1)} MW · browser recompute ${mape(data.actual, data[m.key]).toFixed(2)}%`,
    })),
    { k: "Same hour yesterday (naive) MAPE", v: `${ov["naive_yesterday [lead 1d]"]!["MAPE_%"].toFixed(2)}%`, n: `hot days ${ov["naive_yesterday [lead 1d]"]!["hot_day_MAPE_%"].toFixed(2)}% · the bar to beat` },
    {
      k: `${res.band["nominal_coverage_%"]}% band coverage`, v: `${band["coverage_%"].toFixed(1)}%`,
      n: `mean width ${fmt(band.mean_width_MW, 1)} MW · hot days ${band["hot_day_coverage_%"].toFixed(1)}% · browser ${coverage(data.actual, data.band_lo, data.band_hi).toFixed(1)}%`,
    },
  ];
  $("cards").innerHTML = cards.map((c) => `<div class="card"><div class="k">${c.k}</div><div class="v">${c.v}</div><div class="n">${c.n}</div></div>`).join("");

  // ---- state ----
  const on: Record<ModelKey, boolean> = { gbm: true, sequence: false, ensemble: true };
  let v0 = 0, v1 = 0; // visible window [ms]
  const models = $("models");
  for (const m of MODELS) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" ${on[m.key] ? "checked" : ""}/> <span class="sw" style="background:var(--${m.key})"></span>${m.label}`;
    l.querySelector("input")!.addEventListener("change", (e) => { on[m.key] = (e.target as HTMLInputElement).checked; render(); });
    models.append(l);
  }
  const actualLab = document.createElement("label");
  actualLab.innerHTML = `<span class="sw" style="background:var(--actual)"></span>Actual`;
  models.prepend(actualLab);
  for (const id of ["showBand", "showTemp", "showHot"]) $(id).addEventListener("change", () => render());

  const sel = $<HTMLSelectElement>("hot");
  sel.innerHTML = `<option value="">${hot.length} days ≥ ${data.hot_day_threshold_F}°F…</option>` +
    hot.map((h, i) => `<option value="${i}">${h.date} · ${h.maxTemp.toFixed(0)}°F · peak ${fmt(h.peakLoad)} MW</option>`).join("");
  sel.addEventListener("change", () => {
    const h = hot[+sel.value]; if (!h) return;
    const c = t[h.i0]!; setWindow(c - 3 * DAY, c + 4 * DAY);
  });

  const slider = $<HTMLInputElement>("slider");
  slider.max = String(Math.round((tMax - tMin) / HOUR));
  slider.addEventListener("input", () => { const w = v1 - v0, s = tMin + +slider.value * HOUR; setWindow(s, s + w); });

  const dateIn = $<HTMLInputElement>("date");
  dateIn.min = data.ts_local[0]!.slice(0, 10); dateIn.max = data.ts_local[n - 1]!.slice(0, 10);
  dateIn.addEventListener("change", () => {
    const i = data.ts_local.findIndex((s) => s.startsWith(dateIn.value));
    if (i >= 0) { const w = v1 - v0; setWindow(t[i]!, t[i]! + w); }
  });
  document.querySelectorAll<HTMLButtonElement>("#spans button").forEach((b) =>
    b.addEventListener("click", () => {
      const days = +b.dataset.days!;
      if (days >= 366) setWindow(tMin, tMax); else setWindow(v0, v0 + days * DAY);
    }));
  $("prev").addEventListener("click", () => setWindow(v0 - (v1 - v0), v0));
  $("next").addEventListener("click", () => setWindow(v1, v1 + (v1 - v0)));

  function setWindow(a: number, b: number) {
    let w = Math.min(Math.max(b - a, 12 * HOUR), tMax - tMin);
    a = Math.min(Math.max(a, tMin), tMax - w); b = a + w;
    v0 = a; v1 = b;
    slider.value = String(Math.round((v0 - tMin) / HOUR));
    const i = Math.min(lowerBound(t, v0), n - 1);
    dateIn.value = data.ts_local[i]!.slice(0, 10);
    const days = w / DAY;
    document.querySelectorAll<HTMLButtonElement>("#spans button").forEach((btn) => {
      const d = +btn.dataset.days!;
      btn.classList.toggle("on", d >= 366 ? days > 300 : Math.abs(days - d) < 0.5);
    });
    render();
  }

  // ---- chart ----
  const canvas = $<HTMLCanvasElement>("chart"), tip = $("tip");
  let hoverI = -1;
  const L = 62, R = 50, T = 12, B = 34;

  function geom() {
    const W = canvas.clientWidth, H = canvas.clientHeight;
    const i0 = Math.max(0, lowerBound(t, v0) - 1), i1 = Math.min(n, lowerBound(t, v1) + 1);
    let lo = Infinity, hi = -Infinity, tlo = Infinity, thi = -Infinity;
    const showBand = $<HTMLInputElement>("showBand").checked;
    for (let i = i0; i < i1; i++) {
      lo = Math.min(lo, data.actual[i]!); hi = Math.max(hi, data.actual[i]!);
      for (const m of MODELS) if (on[m.key]) { lo = Math.min(lo, data[m.key][i]!); hi = Math.max(hi, data[m.key][i]!); }
      if (showBand) { lo = Math.min(lo, data.band_lo[i]!); hi = Math.max(hi, data.band_hi[i]!); }
      tlo = Math.min(tlo, data.temp_f[i]!); thi = Math.max(thi, data.temp_f[i]!);
    }
    const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
    tlo = Math.min(tlo, data.hot_day_threshold_F - 5) - 2; thi = Math.max(thi, data.hot_day_threshold_F) + 2;
    const sx = (x: number) => L + ((x - v0) / (v1 - v0)) * (W - L - R);
    const sy = (y: number) => T + (1 - (y - lo) / (hi - lo)) * (H - T - B);
    const st = (y: number) => T + (1 - (y - tlo) / (thi - tlo)) * (H - T - B);
    return { W, H, i0, i1, lo, hi, tlo, thi, sx, sy, st };
  }

  function render() {
    const dpr = window.devicePixelRatio || 1;
    const g0 = geom(), { W, H, i0, i1, sx, sy, st } = g0;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    g.font = "11px ui-sans-serif, system-ui, sans-serif";

    // hot-day shading
    if ($<HTMLInputElement>("showHot").checked) {
      g.fillStyle = css("--hot");
      for (const h of hot) {
        const a = t[h.i0]!, b = t[h.i1 - 1]! + HOUR;
        if (b < v0 || a > v1) continue;
        const x0 = Math.max(L, sx(a)), x1 = Math.min(W - R, sx(b));
        g.fillRect(x0, T, x1 - x0, H - T - B);
        if (x1 - x0 > 44) { g.fillStyle = css("--temp"); g.textAlign = "center"; g.fillText(`≥${data.hot_day_threshold_F}°F`, (x0 + x1) / 2, T + 11); g.fillStyle = css("--hot"); }
      }
    }

    // grid + axes
    g.strokeStyle = css("--line"); g.lineWidth = 1; g.fillStyle = css("--muted");
    for (const yv of niceTicks(g0.lo, g0.hi, 6)) {
      g.beginPath(); g.moveTo(L, sy(yv)); g.lineTo(W - R, sy(yv)); g.stroke();
      g.textAlign = "right"; g.fillText(fmt(yv), L - 6, sy(yv) + 4);
    }
    g.save(); g.translate(14, T + (H - T - B) / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("load (MW)", 0, 0); g.restore();
    const showTemp = $<HTMLInputElement>("showTemp").checked;
    if (showTemp) {
      g.fillStyle = css("--temp"); g.textAlign = "left";
      for (const tv of niceTicks(g0.tlo, g0.thi, 5)) g.fillText(`${tv}°F`, W - R + 6, st(tv) + 4);
    }
    // x ticks: hours / days / months depending on zoom
    g.fillStyle = css("--muted"); g.textAlign = "center";
    const spanDays = (v1 - v0) / DAY;
    let lastX = -1e9;
    for (let i = i0; i < i1; i++) {
      const w = wall(data.ts_local[i]!);
      let lab = "";
      if (spanDays > 62) { if (w.d === 1 && w.h === 0) lab = `${MONTHS[w.m - 1]} ${w.y}`; }
      else if (spanDays > 10) { if (w.h === 0 && (w.d === 1 || w.dow === 1)) lab = `${MONTHS[w.m - 1]} ${w.d}`; }
      else if (spanDays > 2) { if (w.h === 0) lab = `${DOW[w.dow]} ${MONTHS[w.m - 1]} ${w.d}`; }
      else if (w.h % 3 === 0) lab = w.h === 0 ? `${MONTHS[w.m - 1]} ${w.d}` : `${String(w.h).padStart(2, "0")}:00`;
      if (!lab) continue;
      const x = sx(t[i]!);
      if (x < L || x > W - R || x - lastX < 60) continue;
      lastX = x;
      g.strokeStyle = css("--line"); g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke();
      g.fillText(lab, x, H - B + 15);
    }
    g.textAlign = "right"; g.fillText(`${data.ts_local[i0]!.endsWith("-0400") ? "EDT" : "EST"} (New York time)`, W - R, H - 4);

    g.save(); g.beginPath(); g.rect(L, T, W - L - R, H - T - B); g.clip();
    // band
    if ($<HTMLInputElement>("showBand").checked) {
      g.fillStyle = css("--band"); g.beginPath();
      for (let i = i0; i < i1; i++) { const x = sx(t[i]! + HOUR / 2); i === i0 ? g.moveTo(x, sy(data.band_hi[i]!)) : g.lineTo(x, sy(data.band_hi[i]!)); }
      for (let i = i1 - 1; i >= i0; i--) g.lineTo(sx(t[i]! + HOUR / 2), sy(data.band_lo[i]!));
      g.closePath(); g.fill();
    }
    const line = (ys: ArrayLike<number>, color: string, width: number, scale = sy, dash: number[] = []) => {
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
      for (let i = i0; i < i1; i++) { const x = sx(t[i]! + HOUR / 2), y = scale(ys[i]!); i === i0 ? g.moveTo(x, y) : g.lineTo(x, y); }
      g.stroke(); g.setLineDash([]);
    };
    if (showTemp) {
      g.globalAlpha = spanDays > 45 ? 0.45 : 1;
      line(data.temp_f, css("--temp"), spanDays > 45 ? 0.6 : 1, st, spanDays > 45 ? [] : [3, 3]);
      g.globalAlpha = 1;
      g.strokeStyle = css("--temp"); g.globalAlpha = 0.35; g.beginPath(); g.moveTo(L, st(data.hot_day_threshold_F)); g.lineTo(W - R, st(data.hot_day_threshold_F)); g.stroke(); g.globalAlpha = 1;
    }
    const lw = spanDays > 60 ? 0.8 : 1.6;
    for (const m of MODELS) if (on[m.key]) line(data[m.key], css(`--${m.key}`), lw);
    line(data.actual, css("--actual"), lw + 0.3);
    if (hoverI >= 0) {
      const x = sx(t[hoverI]! + HOUR / 2);
      g.strokeStyle = "rgba(255,255,255,0.35)"; g.lineWidth = 1; g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke();
      g.fillStyle = css("--actual"); g.beginPath(); g.arc(x, sy(data.actual[hoverI]!), 3, 0, 7); g.fill();
    }
    g.restore();
    windowStats(i0 + (t[i0]! < v0 ? 1 : 0), lowerBound(t, v1));
  }

  function windowStats(a: number, b: number) {
    const hours = b - a;
    const hotHere = hotIdx.filter((i) => i >= a && i < b);
    let peak = -Infinity, peakI = a, tmax = -Infinity;
    for (let i = a; i < b; i++) { if (data.actual[i]! > peak) { peak = data.actual[i]!; peakI = i; } tmax = Math.max(tmax, data.temp_f[i]!); }
    const parts = [`<span>Window: <b>${fmt(hours)}</b> h (${data.ts_local[a]!.slice(0, 10)} → ${data.ts_local[b - 1]!.slice(0, 10)})</span>`];
    for (const m of MODELS) if (on[m.key]) {
      let s = `<span>${m.label}: MAPE <b>${mape(data.actual, data[m.key], a, b).toFixed(2)}%</b>, MAE ${fmt(mae(data.actual, data[m.key], a, b))} MW`;
      if (hotHere.length) s += `, hot hours ${mapeAt(data.actual, data[m.key], hotHere).toFixed(2)}%`;
      parts.push(s + "</span>");
    }
    parts.push(`<span>80% band covers <b>${coverage(data.actual, data.band_lo, data.band_hi, a, b).toFixed(1)}%</b>, mean width ${fmt(meanWidth(data.band_lo, data.band_hi, a, b))} MW</span>`);
    parts.push(`<span>Peak <b>${fmt(peak)} MW</b> at ${data.ts_local[peakI]!.slice(5, 16).replace("T", " ")} · max ${tmax.toFixed(0)}°F · ${hotHere.length / 24 >= 1 ? Math.round(hotHere.length / 24) : hotHere.length ? "<1" : 0} hot day(s)</span>`);
    $("window").innerHTML = parts.join("") + `<span style="flex-basis:100%;font-size:11px">Window metrics are recomputed live in your browser from the precomputed hourly forecasts.</span>`;
  }

  // ---- interaction: tooltip, wheel zoom, drag pan ----
  const xToT = (x: number) => v0 + ((x - L) / (canvas.clientWidth - L - R)) * (v1 - v0);
  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left;
    if (drag) return;
    const tt = xToT(x) - HOUR / 2;
    let i = lowerBound(t, tt); if (i > 0 && (i >= n || tt - t[i - 1]! < t[i]! - tt)) i--;
    if (x < L || x > r.width - R || i < 0 || i >= n) { hoverI = -1; tip.hidden = true; render(); return; }
    hoverI = i; render();
    const w = wall(data.ts_local[i]!), y = data.actual[i]!;
    const rows = [`<b>${DOW[w.dow]} ${data.ts_local[i]!.slice(0, 10)} ${String(w.h).padStart(2, "0")}:00 ${w.tz}</b>${data.hot_day[i] ? ` <span style="color:var(--temp)">hot day</span>` : ""}`,
      `Actual: <b>${fmt(y)} MW</b>`];
    for (const m of MODELS) if (on[m.key]) rows.push(`<span style="color:var(--${m.key})">${m.label}</span>: ${fmt(data[m.key][i]!)} MW (${(((data[m.key][i]! - y) / y) * 100).toFixed(1)}%)`);
    const inside = y >= data.band_lo[i]! && y <= data.band_hi[i]!;
    rows.push(`80% band: ${fmt(data.band_lo[i]!)}–${fmt(data.band_hi[i]!)} MW ${inside ? "✓ inside" : "✗ outside"}`);
    rows.push(`<span style="color:var(--temp)">Temperature: ${data.temp_f[i]!.toFixed(1)}°F</span>`);
    tip.innerHTML = rows.join("<br>"); tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${x + 14 + tw > r.width ? x - tw - 14 : x + 14}px`; tip.style.top = `${Math.max(0, e.clientY - r.top - 40)}px`;
  });
  canvas.addEventListener("mouseleave", () => { hoverI = -1; tip.hidden = true; render(); });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect(), c = xToT(e.clientX - r.left), k = Math.exp(e.deltaY * 0.0015);
    setWindow(c - (c - v0) * k, c + (v1 - c) * k);
  }, { passive: false });
  let drag: { x: number; a: number; b: number } | null = null;
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, a: v0, b: v1 }; canvas.setPointerCapture(e.pointerId); canvas.classList.add("drag"); tip.hidden = true; });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dt = ((e.clientX - drag.x) / (canvas.clientWidth - L - R)) * (drag.b - drag.a);
    setWindow(drag.a - dt, drag.b - dt);
  });
  const end = () => { drag = null; canvas.classList.remove("drag"); };
  canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
  window.addEventListener("resize", () => render());
  window.addEventListener("keydown", (e) => {
    if ((e.target as HTMLElement).tagName === "INPUT" && (e.target as HTMLInputElement).type !== "checkbox") return;
    if (e.key === "ArrowLeft") setWindow(v0 - (v1 - v0) / 4, v1 - (v1 - v0) / 4);
    if (e.key === "ArrowRight") setWindow(v0 + (v1 - v0) / 4, v1 + (v1 - v0) / 4);
  });

  // ---- by-month bars (precomputed) ----
  const months = Object.entries(res.by_month);
  const maxM = Math.max(...months.flatMap(([, r]) => MODELS.map((m) => r[m.resultsKey] ?? 0)));
  $("monthbars").innerHTML = months.map(([mo, r]) => `<div class="mrow"><div class="mlab">${MONTHS[+mo.slice(5) - 1]} ${mo.slice(0, 4)}</div><div class="mbars">${
    MODELS.map((m) => `<div title="${m.label}: ${r[m.resultsKey]}%" style="display:flex;align-items:center;gap:6px"><div class="mbar" style="width:${(85 * (r[m.resultsKey] ?? 0)) / maxM}%;background:var(--${m.key})"></div><span class="mlab">${r[m.resultsKey]?.toFixed(2)}%</span></div>`).join("")
  }</div></div>`).join("") + `<p class="hint">${MODELS.map((m) => `<span class="sw" style="background:var(--${m.key})"></span>${m.label}`).join(" &nbsp; ")}</p>`;

  // ---- initial view: the week around the test year's peak hour (or ?d=YYYY-MM-DD) ----
  const q = new URLSearchParams(location.search).get("d");
  let start = -1;
  if (q) start = data.ts_local.findIndex((s) => s.startsWith(q));
  if (start < 0) {
    let pk = 0; for (let i = 1; i < n; i++) if (data.actual[i]! > data.actual[pk]!) pk = i;
    start = Math.max(0, pk - 24 * 3 - wall(data.ts_local[pk]!).h);
  }
  const span = q === "year" ? tMax - tMin : 7 * DAY;
  setWindow(q === "year" ? tMin : t[start]!, (q === "year" ? tMin : t[start]!) + span);
}

main().catch((e) => {
  document.body.insertAdjacentHTML("beforeend", `<p style="color:#ff7a66">Failed to load data: ${String(e)}</p>`);
});
