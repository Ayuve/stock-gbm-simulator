/**
 * Pure ES module for Stock GBM & Monte Carlo simulation, CSV cleaning,
 * statistical diagnostics, and benchmark evaluation.
 * Mirrors src/data_loader.py, src/gbm.py, and src/diagnostics.py.
 */

import { defaultRng } from "./numpy-rng.js";

const MIN_OBS = 250;
const MIN_TEST_ROWS = 20;

export function detectCurrency(ticker = "", filename = "") {
  const t = String(ticker || "").trim().toUpperCase();
  const f = String(filename || "").trim().toUpperCase();
  if (t.endsWith(".JK") || f.includes(".JK") || f.includes("BBCA") || f.includes("TLKM") || f.includes("BBRI") || f.includes("ICBP")) {
    return "IDR";
  }
  if (["KO", "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "SPY"].includes(t) || f.includes("KO_")) {
    return "USD";
  }
  return "-";
}

export function formatPrice(val, currency = "USD") {
  if (!Number.isFinite(val)) return "-";
  if (currency === "IDR") {
    return `Rp ${Math.round(val).toLocaleString("en-US")}`;
  }
  if (currency === "USD") {
    return `$${val.toFixed(2)}`;
  }
  return val.toFixed(2);
}

/** Seeded deterministic PRNG (Mulberry32). */
export function createRng(seed = 42) {
  let state = (Number(seed) >>> 0) || 1;
  return function nextFloat() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller transform generating pairs of standard normal variates. */
export function createNormalSampler(seed = 42) {
  const rng = createRng(seed);
  let spare = null;
  return function nextNormal() {
    if (spare !== null) {
      const z = spare;
      spare = null;
      return z;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = rng();
    v = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const angle = 2.0 * Math.PI * v;
    spare = mag * Math.sin(angle);
    return mag * Math.cos(angle);
  };
}

/** Standard normal PDF. */
export function normPdf(z) {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

/** Error function approximation (Abramowitz & Stegun 7.1.26, error < 1.5e-7). */
export function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
  return sign * (1 - poly * Math.exp(-ax * ax));
}

export function normCdf(z) {
  return 0.5 * (1 + erfApprox(z / Math.SQRT2));
}

/** Acklam inverse normal CDF approximation (error < 1.15e-9). */
export function normInv(p) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
    3.754408661907416,
  ];
  const plow = 0.02425;
  const phigh = 1 - plow;

  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  if (p > phigh) {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    return -(
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  const q = p - 0.5;
  const r = q * q;
  return (
    ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
  );
}

/** Parse RFC-4180 CSV lines handling quoted delimiters (, or ;). */
export function parseCsvRows(csvText) {
  const cleanText = String(csvText || "").replace(/^\uFEFF/, "").trim();
  if (!cleanText) return [];

  const firstNewline = cleanText.indexOf("\n");
  const headerSample = firstNewline === -1 ? cleanText : cleanText.slice(0, firstNewline);
  const commaCount = (headerSample.match(/,/g) || []).length;
  const semiCount = (headerSample.match(/;/g) || []).length;
  const delimiter = semiCount > commaCount ? ";" : ",";

  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < cleanText.length; i++) {
    const ch = cleanText[i];
    const next = cleanText[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field.trim());
      field = "";
    } else if (ch === "\r" && next === "\n") {
      row.push(field.trim());
      rows.push(row);
      row = [];
      field = "";
      i++;
    } else if (ch === "\n" || ch === "\r") {
      row.push(field.trim());
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field.trim());
    rows.push(row);
  }
  if (rows.length < 2) return [];

  const headers = rows[0].map((h) => h.trim());
  const objects = [];
  for (let r = 1; r < rows.length; r++) {
    const vals = rows[r];
    if (vals.length === 1 && vals[0] === "") continue;
    const obj = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = vals[c] ?? "";
    }
    objects.push(obj);
  }
  return objects;
}

function matchHeader(headers, candidates) {
  const map = new Map(headers.map((h) => [h.toLowerCase().trim(), h]));
  for (const cand of candidates) {
    const hit = map.get(cand.toLowerCase());
    if (hit !== undefined) return hit;
  }
  return null;
}

function parseNumeric(val) {
  if (typeof val === "number") return Number.isFinite(val) ? val : NaN;
  if (val === null || val === undefined) return NaN;
  let s = String(val).trim();
  if (!s || s === "-" || s.toLowerCase() === "null" || s.toLowerCase() === "nan") return NaN;
  s = s.replace(/[$Rp\s]/gi, "");
  // Handle thousand separators like 1,234.56 or 1.234,56
  if (/^\d{1,3}(,\d{3})+(\.\d+)?$/.test(s)) {
    s = s.replace(/,/g, "");
  } else if (/^\d{1,3}(\.\d{3})+(,\d+)?$/.test(s)) {
    s = s.replace(/\./g, "").replace(",", ".");
  } else if (s.includes(",") && !s.includes(".")) {
    s = s.replace(",", ".");
  }
  const num = Number(s);
  return Number.isFinite(num) ? num : NaN;
}

function normalizeDate(val) {
  if (!val) return null;
  const s = String(val).trim().slice(0, 10);
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) {
    const ms = Date.parse(`${s}T00:00:00Z`);
    return Number.isFinite(ms) ? s : null;
  }
  const slashYmd = s.match(/^(\d{4})\/(\d{2})\/(\d{2})$/);
  if (slashYmd) {
    return `${slashYmd[1]}-${slashYmd[2]}-${slashYmd[3]}`;
  }
  const dmy = String(val).trim().match(/^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$/);
  if (dmy) {
    const day = dmy[1].padStart(2, "0");
    const mon = dmy[2].padStart(2, "0");
    const yr = dmy[3];
    const iso = `${yr}-${mon}-${day}`;
    return Number.isFinite(Date.parse(`${iso}T00:00:00Z`)) ? iso : null;
  }
  const fallback = new Date(val);
  if (!Number.isNaN(fallback.getTime())) {
    return fallback.toISOString().slice(0, 10);
  }
  return null;
}

/**
 * Clean and standardize raw row objects into chronological stock observations
 * matching src/data_loader.py rules.
 */
export function prepareStockData(rawRows, { minRows = MIN_OBS, minTestRows = MIN_TEST_ROWS } = {}) {
  if (!Array.isArray(rawRows) || rawRows.length === 0) {
    throw new Error("Dataset kosong atau tidak dapat dibaca.");
  }
  const headers = Object.keys(rawRows[0]);
  const warnings = [];

  const dateCol = matchHeader(headers, ["Date", "Tanggal", "Timestamp"]);
  if (!dateCol) {
    throw new Error("Kolom tanggal ('Date' atau 'Tanggal') tidak ditemukan.");
  }

  const adjCol = matchHeader(headers, ["Adj Close", "Adj_Close", "AdjClose"]);
  const closeCol = matchHeader(headers, ["Close", "Harga", "Price"]);
  if (!adjCol && !closeCol) {
    throw new Error("Kolom harga ('Adj Close' atau 'Close') tidak ditemukan.");
  }

  if (!adjCol) {
    warnings.push("Kolom 'Adj Close' tidak tersedia; menggunakan kolom 'Close' sebagai harga acuan.");
  }

  const openCol = matchHeader(headers, ["Open"]);
  const highCol = matchHeader(headers, ["High"]);
  const lowCol = matchHeader(headers, ["Low"]);
  const volCol = matchHeader(headers, ["Volume"]);

  const initialLen = rawRows.length;
  const dedupMap = new Map();

  for (const raw of rawRows) {
    const dateStr = normalizeDate(raw[dateCol]);
    if (!dateStr) continue;

    const closeParsed = closeCol ? parseNumeric(raw[closeCol]) : NaN;
    const adjParsed = adjCol ? parseNumeric(raw[adjCol]) : closeParsed;
    if (!Number.isFinite(adjParsed) || adjParsed <= 0) continue;

    const safeClose = Number.isFinite(closeParsed) && closeParsed > 0 ? closeParsed : adjParsed;
    const openVal = openCol ? parseNumeric(raw[openCol]) : NaN;
    const highVal = highCol ? parseNumeric(raw[highCol]) : NaN;
    const lowVal = lowCol ? parseNumeric(raw[lowCol]) : NaN;
    const volVal = volCol ? parseNumeric(raw[volCol]) : 0;

    dedupMap.set(dateStr, {
      Date: dateStr,
      Open: Number.isFinite(openVal) ? openVal : safeClose,
      High: Number.isFinite(highVal) ? highVal : safeClose,
      Low: Number.isFinite(lowVal) ? lowVal : safeClose,
      Close: safeClose,
      AdjClose: adjParsed,
      Volume: Number.isFinite(volVal) ? volVal : 0,
      LogReturn: null,
    });
  }

  const rows = Array.from(dedupMap.values()).sort((a, b) => a.Date.localeCompare(b.Date));
  const dropped = initialLen - rows.length;
  if (dropped > 0) {
    warnings.push(
      `Membersihkan ${dropped} baris tidak valid/duplikat tanggal/harga <= 0 sebelum simulasi.`
    );
  }

  if (rows.length < minRows) {
    throw new Error(
      `Jumlah observasi valid hanya ${rows.length} baris. Diperlukan minimal ${minRows} hari perdagangan (~1 tahun) agar estimasi parameter GBM stabil.`
    );
  }

  for (let i = 1; i < rows.length; i++) {
    rows[i].LogReturn = Math.log(rows[i].AdjClose / rows[i - 1].AdjClose);
  }

  if (rows.length < 750) {
    warnings.push(
      `Peringatan: Data hanya ${rows.length} observasi (< 3 tahun). Hasil estimasi drift dan uji ekor distribusi mungkin kurang stabil.`
    );
  }

  return { rows, warnings, minTestRows };
}

export function mean(arr) {
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

export function sampleStd(arr, m = mean(arr)) {
  if (arr.length < 2) return 0;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    sq += d * d;
  }
  return Math.sqrt(sq / (arr.length - 1));
}

export function quantileSorted(sortedArr, q) {
  const n = sortedArr.length;
  if (n === 0) return NaN;
  if (n === 1) return sortedArr[0];
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sortedArr[lo] * (1 - frac) + sortedArr[hi] * frac;
}

export function quantile(arr, q) {
  const sorted = Float64Array.from(arr).sort();
  return quantileSorted(sorted, q);
}

/** Estimate daily & annualized GBM parameters on training slice. */
export function estimateGbmParams(trainRows, tradingDays = 252) {
  const rTrain = [];
  for (const row of trainRows) {
    if (row.LogReturn !== null && Number.isFinite(row.LogReturn)) {
      rTrain.push(row.LogReturn);
    }
  }
  const rBar = mean(rTrain);
  const sigmaHat = sampleStd(rTrain, rBar);
  const muHat = rBar + 0.5 * sigmaHat * sigmaHat;
  const s0 = trainRows[trainRows.length - 1].AdjClose;

  return {
    rTrain,
    rBar,
    sigmaHat,
    muHat,
    muAnnualPct: muHat * tradingDays * 100,
    sigmaAnnualPct: sigmaHat * Math.sqrt(tradingDays) * 100,
    s0,
  };
}

/**
 * Run GBM Monte Carlo simulation.
 * Returns array of horizon steps; each step holds Float64Array(nSim) simulated prices
 * (plus t=0 row when includeInitial=true).
 */
export function runGbmSimulation(s0, muHat, sigmaHat, horizon, nSim = 1000, seed = 42, dt = 1.0) {
  const rng = defaultRng(seed);
  const drift = (muHat - 0.5 * sigmaHat * sigmaHat) * dt;
  const vol = sigmaHat * Math.sqrt(dt);

  const steps = new Array(horizon + 1);
  steps[0] = new Float64Array(nSim).fill(s0);

  let prev = steps[0];
  for (let t = 1; t <= horizon; t++) {
    const cur = new Float64Array(nSim);
    for (let s = 0; s < nSim; s++) {
      const z = rng.standardNormal();
      cur[s] = prev[s] * Math.exp(drift + vol * z);
    }
    steps[t] = cur;
    prev = cur;
  }
  return steps;
}

/** Summarize simulated paths vs actual test prices. */
export function summarizeSimulation(paths, actualPrices, s0, muHat, sigmaHat) {
  const horizon = actualPrices.length;
  const nSim = paths[0].length;
  const median = new Float64Array(horizon);
  const meanPath = new Float64Array(horizon);
  const ciLow = new Float64Array(horizon);
  const ciHigh = new Float64Array(horizon);
  const apeDaily = new Float64Array(horizon);

  const temp = new Float64Array(nSim);
  let coveredFull = 0;
  let covered20 = 0;
  const k20 = Math.min(20, horizon);

  for (let t = 0; t < horizon; t++) {
    const stepPrices = paths[t + 1];
    let sum = 0;
    for (let s = 0; s < nSim; s++) {
      const v = stepPrices[s];
      temp[s] = v;
      sum += v;
    }
    temp.sort();
    const med = quantileSorted(temp, 0.5);
    const lo = quantileSorted(temp, 0.025);
    const hi = quantileSorted(temp, 0.975);

    median[t] = med;
    meanPath[t] = sum / nSim;
    ciLow[t] = lo;
    ciHigh[t] = hi;

    const act = actualPrices[t];
    apeDaily[t] = Math.abs((act - med) / act) * 100;
    if (act >= lo && act <= hi) {
      coveredFull++;
      if (t < k20) covered20++;
    }
  }

  const finalDist = Float64Array.from(paths[horizon]);
  const finalActual = actualPrices[horizon - 1];
  let lessCount = 0;
  for (let s = 0; s < nSim; s++) {
    if (finalDist[s] <= finalActual) lessCount++;
  }

  return {
    median,
    mean: meanPath,
    ciLow,
    ciHigh,
    finalDist,
    coverage95: (coveredFull / horizon) * 100,
    coverage20: (covered20 / k20) * 100,
    finalPercentile: (lessCount / nSim) * 100,
    apeDaily,
    meanTh: s0 * Math.exp(muHat * horizon),
    medianTh: s0 * Math.exp((muHat - 0.5 * sigmaHat * sigmaHat) * horizon),
  };
}

/** Empirical Historical Bootstrap simulation (resampling historical daily log returns). */
export function runBootstrapSimulation(s0, rTrain, horizon, nSim = 1000, seed = 42) {
  const rng = createRng(seed);
  const nRet = rTrain.length;
  const steps = new Array(horizon + 1);
  steps[0] = new Float64Array(nSim).fill(s0);

  let prev = steps[0];
  for (let t = 1; t <= horizon; t++) {
    const cur = new Float64Array(nSim);
    for (let s = 0; s < nSim; s++) {
      const idx = Math.floor(rng() * nRet);
      cur[s] = prev[s] * Math.exp(rTrain[idx]);
    }
    steps[t] = cur;
    prev = cur;
  }
  return steps;
}

export function computeMetrics(yTrue, yPred) {
  const n = yTrue.length;
  let sumAbs = 0;
  let sumSq = 0;
  let sumPct = 0;
  for (let i = 0; i < n; i++) {
    const diff = yTrue[i] - yPred[i];
    sumAbs += Math.abs(diff);
    sumSq += diff * diff;
    sumPct += Math.abs(diff / yTrue[i]) * 100;
  }
  return {
    mae: sumAbs / n,
    rmse: Math.sqrt(sumSq / n),
    mape: sumPct / n,
  };
}

export function acfManual(arr, nlags = 20) {
  const n = arr.length;
  const m = mean(arr);
  const centered = new Float64Array(n);
  let denom = 0;
  for (let i = 0; i < n; i++) {
    const c = arr[i] - m;
    centered[i] = c;
    denom += c * c;
  }
  const out = new Array(nlags).fill(0);
  if (denom === 0) return out;
  for (let k = 1; k <= nlags; k++) {
    let num = 0;
    for (let i = k; i < n; i++) {
      num += centered[i] * centered[i - k];
    }
    out[k - 1] = num / denom;
  }
  return out;
}

/**
 * Statistical normality & ARCH (r^2 ACF) diagnostics matching src/diagnostics.py.
 * - skewness & excessKurtosis match pandas Series.skew() and Series.kurtosis()
 * - jbStat & jbP match scipy.stats.jarque_bera()
 * - Anderson-Darling A^2 with Stephens small-sample correction provides exact curve-fit test
 */
export function computeDiagnostics(rArr, nlags = 20) {
  const n = rArr.length;
  const m = mean(rArr);
  const s = sampleStd(rArr, m);

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  let sumZ3 = 0;
  let sumZ4 = 0;
  const r2 = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const d = rArr[i] - m;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
    const z = d / s;
    sumZ3 += z * z * z;
    sumZ4 += z * z * z * z;
    r2[i] = rArr[i] * rArr[i];
  }

  // Population moments for Jarque-Bera (matches scipy.stats.jarque_bera)
  const popVar = m2 / n;
  const popSkew = (m3 / n) / Math.pow(popVar, 1.5);
  const popExKurt = (m4 / n) / (popVar * popVar) - 3;
  const jbStat = (n / 6) * (popSkew * popSkew + (popExKurt * popExKurt) / 4);
  const jbP = Math.exp(-jbStat / 2);

  // Sample moments matching pandas .skew() and .kurtosis()
  const skewness = n > 2 ? (n / ((n - 1) * (n - 2))) * sumZ3 : popSkew;
  const excessKurtosis =
    n > 3
      ? ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * sumZ4 -
        (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3))
      : popExKurt;

  // Anderson-Darling A^2 test on standardized sorted sample
  const zSorted = Float64Array.from(rArr, (v) => (v - m) / s).sort();
  let adSum = 0;
  for (let i = 0; i < n; i++) {
    const p1 = Math.max(1e-15, Math.min(1 - 1e-15, normCdf(zSorted[i])));
    const p2 = Math.max(1e-15, Math.min(1 - 1e-15, normCdf(zSorted[n - 1 - i])));
    adSum += (2 * i + 1) * (Math.log(p1) + Math.log(1 - p2));
  }
  const adRaw = -n - adSum / n;
  const adStat = adRaw * (1 + 0.75 / n + 2.25 / (n * n));
  let adP = 0;
  if (adStat >= 0.6) adP = Math.exp(1.2937 - 5.709 * adStat + 0.0186 * adStat * adStat);
  else if (adStat >= 0.34) adP = Math.exp(0.9177 - 4.279 * adStat - 1.38 * adStat * adStat);
  else if (adStat >= 0.2) adP = 1 - Math.exp(-8.318 + 42.796 * adStat - 59.938 * adStat * adStat);
  else adP = 1 - Math.exp(-13.436 + 101.14 * adStat - 223.73 * adStat * adStat);
  adP = Math.max(0, Math.min(1, adP));

  // QQ-plot points
  const rSorted = Float64Array.from(rArr).sort();
  const qqTheoretical = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i + 0.5) / n;
    qqTheoretical[i] = normInv(p);
  }

  return {
    n,
    mean: m,
    std: s,
    skewness,
    excessKurtosis,
    jbStat,
    jbP,
    adStat,
    adP,
    acfR: acfManual(rArr, nlags),
    acfR2: acfManual(r2, nlags),
    confBound: 1.96 / Math.sqrt(n),
    qqTheoretical,
    qqSample: zSorted,
    rSorted,
  };
}

export function evaluateBenchmarks(actualPrices, simMedian, s0, testDates) {
  const hFull = actualPrices.length;
  const k = Math.min(20, hFull);
  const naive = new Float64Array(hFull).fill(s0);

  const gbm20 = computeMetrics(actualPrices.slice(0, k), simMedian.slice(0, k));
  const naive20 = computeMetrics(actualPrices.slice(0, k), naive.slice(0, k));
  const gbmAll = computeMetrics(actualPrices, simMedian);
  const naiveAll = computeMetrics(actualPrices, naive);

  const evalRows = [
    { model: "Median Simulasi GBM", horizon: `${k} Hari Pertama`, ...gbm20 },
    { model: "Pembanding Naif (Tetap S0)", horizon: `${k} Hari Pertama`, ...naive20 },
    { model: "Median Simulasi GBM", horizon: `Seluruh Uji (${hFull} Hari)`, ...gbmAll },
    { model: "Pembanding Naif (Tetap S0)", horizon: `Seluruh Uji (${hFull} Hari)`, ...naiveAll },
  ];

  const bounds = [
    [0, 60],
    [60, 120],
    [120, 252],
    [252, hFull],
  ];
  const periodRows = [];
  for (const [a, b] of bounds) {
    if (a >= hFull) continue;
    const end = Math.min(b, hFull);
    if (end <= a) continue;
    const m = computeMetrics(actualPrices.slice(a, end), simMedian.slice(a, end));
    periodRows.push({
      periode: `Hari ${a + 1} - ${end}`,
      rentang: `${testDates[a]} s.d. ${testDates[end - 1]}`,
      mae: m.mae,
      rmse: m.rmse,
      mape: m.mape,
    });
  }

  return {
    evalRows,
    periodRows,
    gbm20,
    gbmAll,
    naiveAll,
  };
}

export function evaluateSeedSensitivity(s0, muHat, sigmaHat, actualPrices, nSim = 1000, nSeeds = 100) {
  const hFull = actualPrices.length;
  const k = Math.min(20, hFull);
  const mape20List = [];
  const mapeAllList = [];

  for (let sd = 1; sd <= nSeeds; sd++) {
    const paths = runGbmSimulation(s0, muHat, sigmaHat, hFull, nSim, sd);
    const med = new Float64Array(hFull);
    const buf = new Float64Array(nSim);
    for (let t = 0; t < hFull; t++) {
      buf.set(paths[t + 1]);
      buf.sort();
      med[t] = quantileSorted(buf, 0.5);
    }
    mape20List.push(computeMetrics(actualPrices.slice(0, k), med.slice(0, k)).mape);
    mapeAllList.push(computeMetrics(actualPrices, med).mape);
  }

  const m20Min = Math.min(...mape20List);
  const m20Max = Math.max(...mape20List);
  const m20Mean = mean(mape20List);
  const mAllMin = Math.min(...mapeAllList);
  const mAllMax = Math.max(...mapeAllList);
  const mAllMean = mean(mapeAllList);

  return {
    mape20List,
    mapeAllList,
    m20Min,
    m20Mean,
    m20Max,
    mAllMin,
    mAllMean,
    mAllMax,
  };
}

/**
 * Chunked non-blocking 100-seed sensitivity runner for the browser UI.
 * Yields to the event loop between small batches so the browser never freezes.
 */
export async function evaluateSeedSensitivityAsync(
  s0,
  muHat,
  sigmaHat,
  actualPrices,
  nSim = 1000,
  nSeeds = 100,
  { batchSize = 2, onProgress = null, shouldAbort = null } = {}
) {
  const hFull = actualPrices.length;
  const k = Math.min(20, hFull);
  const actual20 = actualPrices.slice(0, k);
  const mape20List = [];
  const mapeAllList = [];
  const buf = new Float64Array(nSim);
  const med = new Float64Array(hFull);

  for (let sd = 1; sd <= nSeeds; sd++) {
    if (shouldAbort && shouldAbort()) return null;

    const paths = runGbmSimulation(s0, muHat, sigmaHat, hFull, nSim, sd);
    for (let t = 0; t < hFull; t++) {
      buf.set(paths[t + 1]);
      buf.sort();
      med[t] = quantileSorted(buf, 0.5);
    }
    mape20List.push(computeMetrics(actual20, med.slice(0, k)).mape);
    mapeAllList.push(computeMetrics(actualPrices, med).mape);

    if (sd % batchSize === 0 || sd === nSeeds) {
      if (onProgress) onProgress(sd, nSeeds);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  return {
    mape20List,
    mapeAllList,
    m20Min: Math.min(...mape20List),
    m20Mean: mean(mape20List),
    m20Max: Math.max(...mape20List),
    mAllMin: Math.min(...mapeAllList),
    mAllMean: mean(mapeAllList),
    mAllMax: Math.max(...mapeAllList),
  };
}
