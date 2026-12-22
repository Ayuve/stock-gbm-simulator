import {
  computeDiagnostics,
  computeMetrics,
  detectCurrency,
  estimateGbmParams,
  evaluateBenchmarks,
  evaluateSeedSensitivityAsync,
  formatPrice,
  mean,
  normPdf,
  parseCsvRows,
  prepareStockData,
  quantile,
  runBootstrapSimulation,
  runGbmSimulation,
  sampleStd,
  summarizeSimulation,
} from "/gbm-engine.js";

const PLOT_BG = "#0b0f17";
const PAPER_BG = "#131923";
const GRID_COLOR = "rgba(148, 163, 184, 0.14)";
const FONT_SPEC = { color: "#f1f5f9", family: "Inter, -apple-system, sans-serif", size: 12 };
const PLOT_CONFIG = { responsive: true, displaylogo: false, displayModeBar: "hover" };

const state = {
  rawRows: null,
  prepared: null,
  sourceLabel: "KO (Data Default 2019-2026)",
  currency: "USD",
  histRange: "all",
  lastResult: null,
  seedSensRunId: 0,
};

const els = {
  sidebar: document.getElementById("sidebar"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  sourceRadios: document.querySelectorAll('input[name="dataSource"]'),
  sourceCards: document.querySelectorAll("#sourceRadioGroup .radio-option"),
  yahooPanel: document.getElementById("yahooPanel"),
  csvPanel: document.getElementById("csvPanel"),
  presetTicker: document.getElementById("presetTicker"),
  customTickerWrap: document.getElementById("customTickerWrap"),
  customTickerInput: document.getElementById("customTickerInput"),
  startDateInput: document.getElementById("startDateInput"),
  endDateInput: document.getElementById("endDateInput"),
  fetchYahooBtn: document.getElementById("fetchYahooBtn"),
  yahooStatus: document.getElementById("yahooStatus"),
  csvFileInput: document.getElementById("csvFileInput"),
  csvFileName: document.getElementById("csvFileName"),
  trainPctSlider: document.getElementById("trainPctSlider"),
  trainPctLabel: document.getElementById("trainPctLabel"),
  nSimSlider: document.getElementById("nSimSlider"),
  nSimLabel: document.getElementById("nSimLabel"),
  seedInput: document.getElementById("seedInput"),
  sampleShowSlider: document.getElementById("sampleShowSlider"),
  sampleShowLabel: document.getElementById("sampleShowLabel"),
  activeDatasetBadge: document.getElementById("activeDatasetBadge"),
  activeDateBadge: document.getElementById("activeDateBadge"),
  statusAlert: document.getElementById("statusAlert"),
  shortDataWarning: document.getElementById("shortDataWarning"),
  summaryBanner: document.getElementById("summaryBanner"),
  kpiTotal: document.getElementById("kpiTotal"),
  kpiSplitSub: document.getElementById("kpiSplitSub"),
  kpiS0: document.getElementById("kpiS0"),
  kpiS0Sub: document.getElementById("kpiS0Sub"),
  kpiDrift: document.getElementById("kpiDrift"),
  kpiDriftSub: document.getElementById("kpiDriftSub"),
  kpiVol: document.getElementById("kpiVol"),
  kpiMape: document.getElementById("kpiMape"),
  kpiMape20: document.getElementById("kpiMape20"),
  tabButtons: document.querySelectorAll(".tab-btn"),
  tabPanels: document.querySelectorAll(".tab-panel"),
  captionMonteCarlo: document.getElementById("captionMonteCarlo"),
  captionActualVsSim: document.getElementById("captionActualVsSim"),
  captionShortHorizon: document.getElementById("captionShortHorizon"),
  accuracyTableWrap: document.getElementById("accuracyTableWrap"),
  subperiodTableWrap: document.getElementById("subperiodTableWrap"),
  histRangeGroup: document.getElementById("histRangeGroup"),
  sampleDataTableWrap: document.getElementById("sampleDataTableWrap"),
  descStatsTableWrap: document.getElementById("descStatsTableWrap"),
  diagSkew: document.getElementById("diagSkew"),
  diagKurt: document.getElementById("diagKurt"),
  diagJbStat: document.getElementById("diagJbStat"),
  diagJbP: document.getElementById("diagJbP"),
  diagNormStatus: document.getElementById("diagNormStatus"),
  diagNormSub: document.getElementById("diagNormSub"),
  diagInterpretation: document.getElementById("diagInterpretation"),
  trainTestStatsTableWrap: document.getElementById("trainTestStatsTableWrap"),
  runSeedSensBtn: document.getElementById("runSeedSensBtn"),
  seedSensOutput: document.getElementById("seedSensOutput"),
  seedSensAlert: document.getElementById("seedSensAlert"),
  bootstrapTableWrap: document.getElementById("bootstrapTableWrap"),
  varAlert: document.getElementById("varAlert"),
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showError(msg) {
  els.statusAlert.textContent = msg;
  els.statusAlert.classList.remove("hidden");
}

function clearError() {
  els.statusAlert.textContent = "";
  els.statusAlert.classList.add("hidden");
}

function showWarnings(warnings) {
  if (!warnings || warnings.length === 0) {
    els.shortDataWarning.classList.add("hidden");
    els.shortDataWarning.innerHTML = "";
    return;
  }
  els.shortDataWarning.innerHTML = warnings.map((w) => `<div>${esc(w)}</div>`).join("");
  els.shortDataWarning.classList.remove("hidden");
}

function renderHtmlTable(columns, rows) {
  const thead = `<thead><tr>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map((r) => `<tr>${r.map((cell) => `<td>${esc(cell)}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  return `<table>${thead}${tbody}</table>`;
}

function getSettings() {
  return {
    trainPct: Number(els.trainPctSlider.value) || 80,
    nSim: Number(els.nSimSlider.value) || 1000,
    seed: Math.max(0, Math.min(99999, Math.round(Number(els.seedInput.value) || 42))),
    sampleShow: Number(els.sampleShowSlider.value) || 60,
  };
}

function runPipeline() {
  if (!state.prepared) return;
  clearError();

  const { rows } = state.prepared;
  const { trainPct, nSim, seed, sampleShow } = getSettings();
  const splitIdx = Math.floor(rows.length * (trainPct / 100));
  const trainRows = rows.slice(0, splitIdx);
  const testRows = rows.slice(splitIdx);

  if (testRows.length < 20) {
    showError(
      `Data uji hanya ${testRows.length} baris (minimal 20). Turunkan 'Porsi Data Latih (%)' atau gunakan dataset lebih panjang.`
    );
    return;
  }

  const currency = state.currency;
  const params = estimateGbmParams(trainRows);
  const testPrices = Float64Array.from(testRows, (r) => r.AdjClose);
  const testDates = testRows.map((r) => r.Date);
  const horizon = testRows.length;

  const paths = runGbmSimulation(params.s0, params.muHat, params.sigmaHat, horizon, nSim, seed);
  const summary = summarizeSimulation(paths, testPrices, params.s0, params.muHat, params.sigmaHat);
  const bench = evaluateBenchmarks(testPrices, summary.median, params.s0, testDates);
  const diag = computeDiagnostics(params.rTrain, 20);

  const bootPaths = runBootstrapSimulation(params.s0, params.rTrain, horizon, nSim, seed);
  const bootMedian = new Float64Array(horizon);
  const tmpBuf = new Float64Array(nSim);
  for (let t = 0; t < horizon; t++) {
    tmpBuf.set(bootPaths[t + 1]);
    tmpBuf.sort();
    bootMedian[t] = quantile(tmpBuf, 0.5);
  }
  const bootM = computeMetrics(testPrices, bootMedian);
  const var95Pct = quantile(params.rTrain, 0.05) * 100;

  state.lastResult = {
    rows,
    trainRows,
    testRows,
    testPrices,
    testDates,
    params,
    paths,
    summary,
    bench,
    diag,
    bootM,
    var95Pct,
    nSim,
    seed,
    sampleShow,
    currency,
  };

  state.seedSensRunId++;
  els.seedSensOutput.classList.add("hidden");
  renderHeaderAndKpis();
  renderTab1();
  renderTab2();
  renderTab3();
  renderTab4();
  resizeVisibleCharts();
}

function renderHeaderAndKpis() {
  const { rows, trainRows, testRows, params, summary, bench, nSim, currency } = state.lastResult;
  const kHorizon = Math.min(20, testRows.length);
  const mape20 = bench.gbm20.mape;
  const mapeAll = bench.gbmAll.mape;
  const naiveMape = bench.naiveAll.mape;
  const priceLabel = currency !== "-" ? ` ${currency}` : "";

  els.activeDatasetBadge.textContent = `Dataset: ${state.sourceLabel}`;
  els.activeDateBadge.textContent = `Periode: ${rows[0].Date} s.d. ${rows[rows.length - 1].Date}`;

  els.summaryBanner.innerHTML =
    `<strong>Ringkasan Hasil (${esc(state.sourceLabel)}):</strong> Model membaca data <strong>${trainRows.length.toLocaleString("id-ID")} hari</strong>, lalu mencoba menebak harga pada <strong>${testRows.length.toLocaleString("id-ID")} hari berikutnya</strong> lewat <strong>${nSim.toLocaleString("id-ID")}</strong> skenario acak. Hasilnya, rata-rata prediksi meleset <strong>${mapeAll.toFixed(2)}%</strong> (pada 20 hari pertama hanya meleset <strong>${mape20.toFixed(2)}%</strong>) dibanding pembanding diam (<strong>${naiveMape.toFixed(2)}%</strong>), dan <strong>${summary.coverage95.toFixed(2)}%</strong> harga asli masuk di dalam area perkiraan 95%.`;

  els.kpiTotal.textContent = rows.length.toLocaleString("id-ID");
  els.kpiSplitSub.textContent = `Latih ${trainRows.length} · Uji ${testRows.length}`;
  els.kpiS0.textContent = formatPrice(params.s0, currency);
  els.kpiS0Sub.textContent = `Akhir data latih${priceLabel ? ` (${currency})` : ""}`;
  els.kpiDrift.textContent = `${params.muAnnualPct >= 0 ? "+" : ""}${params.muAnnualPct.toFixed(2)}%`;
  els.kpiVol.textContent = `${params.sigmaAnnualPct.toFixed(2)}%`;
  els.kpiMape.textContent = `${mapeAll.toFixed(2)}%`;
  els.kpiMape20.textContent = `${kHorizon} hari awal: ${mape20.toFixed(2)}%`;
}

function renderTab1() {
  const {
    testDates,
    testPrices,
    paths,
    summary,
    bench,
    nSim,
    sampleShow,
    currency,
  } = state.lastResult;
  const horizon = testPrices.length;
  const showCount = Math.min(sampleShow, nSim);
  const yUnit = currency !== "-" ? `Harga (${currency})` : "Harga";

  // 1. Monte Carlo + Histogram dual subplot via Plotly domains
  const tracesMc = [];
  for (let s = 0; s < showCount; s++) {
    const yPath = new Array(horizon);
    for (let t = 0; t < horizon; t++) yPath[t] = paths[t + 1][s];
    tracesMc.push({
      x: testDates,
      y: yPath,
      type: "scatter",
      mode: "lines",
      line: { width: 1, color: "rgba(148, 163, 184, 0.22)" },
      hoverinfo: "skip",
      showlegend: false,
      xaxis: "x",
      yaxis: "y",
    });
  }

  const ciHighArr = Array.from(summary.ciHigh);
  const ciLowArr = Array.from(summary.ciLow);
  const medianArr = Array.from(summary.median);
  const meanArr = Array.from(summary.mean);
  const actualArr = Array.from(testPrices);

  tracesMc.push({
    x: testDates,
    y: ciHighArr,
    type: "scatter",
    mode: "lines",
    line: { width: 0 },
    showlegend: false,
    hoverinfo: "skip",
    xaxis: "x",
    yaxis: "y",
  });
  tracesMc.push({
    x: testDates,
    y: ciLowArr,
    type: "scatter",
    mode: "lines",
    fill: "tonexty",
    fillcolor: "rgba(20, 184, 166, 0.16)",
    line: { width: 0 },
    name: "Rentang Kemungkinan 95%",
    xaxis: "x",
    yaxis: "y",
  });
  tracesMc.push({
    x: testDates,
    y: medianArr,
    type: "scatter",
    mode: "lines",
    line: { color: "#14b8a6", width: 2.2, dash: "dash" },
    name: "Tebakan Tengah (Median)",
    xaxis: "x",
    yaxis: "y",
  });
  tracesMc.push({
    x: testDates,
    y: meanArr,
    type: "scatter",
    mode: "lines",
    line: { color: "#f59e0b", width: 1.8, dash: "dot" },
    name: "Rata-rata Skenario",
    xaxis: "x",
    yaxis: "y",
  });
  tracesMc.push({
    x: testDates,
    y: actualArr,
    type: "scatter",
    mode: "lines",
    line: { color: "#f1f5f9", width: 2.6 },
    name: "Harga Asli",
    xaxis: "x",
    yaxis: "y",
  });

  const finalArr = Array.from(summary.finalDist);
  const actualEnd = actualArr[horizon - 1];
  tracesMc.push({
    y: finalArr,
    type: "histogram",
    orientation: "h",
    nbinsy: 35,
    marker: { color: "rgba(20, 184, 166, 0.68)", line: { color: "#0e1117", width: 0.6 } },
    name: "Sebaran Harga Akhir",
    showlegend: false,
    xaxis: "x2",
    yaxis: "y2",
  });

  const shapesMc = [
    {
      type: "line",
      xref: "x2 domain",
      yref: "y2",
      x0: 0,
      x1: 1,
      y0: actualEnd,
      y1: actualEnd,
      line: { color: "#f1f5f9", width: 2 },
    },
    {
      type: "line",
      xref: "x2 domain",
      yref: "y2",
      x0: 0,
      x1: 1,
      y0: summary.medianTh,
      y1: summary.medianTh,
      line: { color: "#14b8a6", width: 1.6, dash: "dash" },
    },
    {
      type: "line",
      xref: "x2 domain",
      yref: "y2",
      x0: 0,
      x1: 1,
      y0: summary.meanTh,
      y1: summary.meanTh,
      line: { color: "#f59e0b", width: 1.6, dash: "dot" },
    },
  ];

  Plotly.react(
    "chartMonteCarlo",
    tracesMc,
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 54, r: 22, b: 48, l: 64 },
      hovermode: "x unified",
      legend: { orientation: "h", y: 1.12, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: { domain: [0, 0.72], gridcolor: GRID_COLOR, title: "Tanggal Uji" },
      yaxis: { title: yUnit, gridcolor: GRID_COLOR },
      xaxis2: { domain: [0.76, 1], gridcolor: GRID_COLOR, title: "Frekuensi" },
      yaxis2: { matches: "y", anchor: "x2", gridcolor: GRID_COLOR, showticklabels: false },
      shapes: shapesMc,
      annotations: [
        {
          xref: "x2 domain",
          yref: "y2",
          x: 0.98,
          y: actualEnd,
          xanchor: "right",
          yanchor: "bottom",
          showarrow: false,
          text: `Aktual ${formatPrice(actualEnd, currency)}`,
          font: { size: 10, color: "#f1f5f9" },
          bgcolor: "rgba(14,17,23,0.72)",
        },
        {
          xref: "x2 domain",
          yref: "y2",
          x: 0.98,
          y: summary.medianTh,
          xanchor: "right",
          yanchor: "top",
          showarrow: false,
          text: `Median Teoritis ${formatPrice(summary.medianTh, currency)}`,
          font: { size: 10, color: "#14b8a6" },
          bgcolor: "rgba(14,17,23,0.72)",
        },
      ],
    },
    PLOT_CONFIG
  );

  els.captionMonteCarlo.textContent = `Sebanyak ${summary.coverage95.toFixed(2)}% harga asli berada di dalam area kemungkinan 95%. Pada hari terakhir (${testDates[horizon - 1]}), harga asli ada di persentil ke-${summary.finalPercentile.toFixed(1)}% dari seluruh skenario.`;

  // 2. Actual vs Simulation + Daily APE%
  const apeArr = Array.from(summary.apeDaily);
  const tracesAct = [
    {
      x: testDates,
      y: actualArr,
      type: "scatter",
      mode: "lines",
      name: "Harga Asli",
      line: { color: "#f1f5f9", width: 2.5 },
      xaxis: "x",
      yaxis: "y",
    },
    {
      x: testDates,
      y: medianArr,
      type: "scatter",
      mode: "lines",
      name: "Median Simulasi",
      line: { color: "#14b8a6", width: 2.1, dash: "dash" },
      xaxis: "x",
      yaxis: "y",
    },
    {
      x: testDates,
      y: new Array(horizon).fill(state.lastResult.params.s0),
      type: "scatter",
      mode: "lines",
      name: `Pembanding Naif (${formatPrice(state.lastResult.params.s0, currency)})`,
      line: { color: "#64748b", width: 1.5, dash: "dot" },
      xaxis: "x",
      yaxis: "y",
    },
    {
      x: testDates,
      y: apeArr,
      type: "scatter",
      mode: "lines",
      fill: "tozeroy",
      fillcolor: "rgba(244, 63, 94, 0.2)",
      line: { color: "#f43f5e", width: 1.8 },
      name: "Selisih Error Harian (%)",
      xaxis: "x",
      yaxis: "y2",
    },
  ];

  Plotly.react(
    "chartActualVsSim",
    tracesAct,
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 52, r: 22, b: 44, l: 64 },
      hovermode: "x unified",
      legend: { orientation: "h", y: 1.13, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: { matches: "x", anchor: "y2", gridcolor: GRID_COLOR, title: "Tanggal Uji" },
      yaxis: { domain: [0.36, 1], title: yUnit, gridcolor: GRID_COLOR },
      yaxis2: { domain: [0, 0.28], title: "APE (%)", gridcolor: GRID_COLOR },
    },
    PLOT_CONFIG
  );
  els.captionActualVsSim.textContent = "Panel atas membandingkan harga asli terhadap median simulasi dan baseline naif; panel bawah menunjukkan selisih error persentase (APE) harian.";

  // 3. Tables + Short Horizon 20 days
  const accCols = ["Model", "Horizon", "MAE", "RMSE", "MAPE (%)"];
  const accRows = bench.evalRows.map((r) => [
    r.model,
    r.horizon,
    formatPrice(r.mae, currency),
    formatPrice(r.rmse, currency),
    `${r.mape.toFixed(2)}%`,
  ]);
  els.accuracyTableWrap.innerHTML = renderHtmlTable(accCols, accRows);

  const subCols = ["Periode", "Rentang Tanggal", "MAE", "RMSE", "MAPE (%)"];
  const subRows = bench.periodRows.map((r) => [
    r.periode,
    r.rentang,
    formatPrice(r.mae, currency),
    formatPrice(r.rmse, currency),
    `${r.mape.toFixed(2)}%`,
  ]);
  els.subperiodTableWrap.innerHTML = renderHtmlTable(subCols, subRows);

  const k = Math.min(20, horizon);
  const d20 = testDates.slice(0, k);
  Plotly.react(
    "chartShortHorizon",
    [
      {
        x: d20,
        y: ciHighArr.slice(0, k),
        type: "scatter",
        mode: "lines",
        line: { width: 0 },
        showlegend: false,
        hoverinfo: "skip",
      },
      {
        x: d20,
        y: ciLowArr.slice(0, k),
        type: "scatter",
        mode: "lines",
        fill: "tonexty",
        fillcolor: "rgba(20, 184, 166, 0.16)",
        line: { width: 0 },
        name: "Rentang 95%",
      },
      {
        x: d20,
        y: medianArr.slice(0, k),
        type: "scatter",
        mode: "lines+markers",
        line: { color: "#14b8a6", width: 2, dash: "dash" },
        marker: { size: 5 },
        name: "Tebakan Tengah",
      },
      {
        x: d20,
        y: actualArr.slice(0, k),
        type: "scatter",
        mode: "lines+markers",
        line: { color: "#f1f5f9", width: 2.3 },
        marker: { size: 5 },
        name: "Harga Asli",
      },
    ],
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 50, r: 16, b: 44, l: 58 },
      hovermode: "x unified",
      legend: { orientation: "h", y: 1.16, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: { gridcolor: GRID_COLOR, title: `${k} Hari Awal` },
      yaxis: { gridcolor: GRID_COLOR, title: yUnit },
    },
    PLOT_CONFIG
  );
  els.captionShortHorizon.textContent = `Cakupan rentang 95% pada ${k} hari pertama: ${summary.coverage20.toFixed(1)}% (MAPE ${bench.gbm20.mape.toFixed(2)}%).`;
}

function getFilteredHistoricalRows() {
  const { rows } = state.lastResult;
  if (state.histRange === "all") return rows;
  const lastDate = new Date(`${rows[rows.length - 1].Date}T00:00:00Z`);
  const cutoff = new Date(lastDate);
  if (state.histRange === "6m") cutoff.setUTCMonth(cutoff.getUTCMonth() - 6);
  else if (state.histRange === "1y") cutoff.setUTCFullYear(cutoff.getUTCFullYear() - 1);
  else if (state.histRange === "3y") cutoff.setUTCFullYear(cutoff.getUTCFullYear() - 3);
  const cutoffStr = cutoff.toISOString().slice(0, 10);
  const filtered = rows.filter((r) => r.Date >= cutoffStr);
  return filtered.length > 5 ? filtered : rows;
}

function renderTab2() {
  const { rows, currency } = state.lastResult;
  const filtered = getFilteredHistoricalRows();
  const dates = filtered.map((r) => r.Date);
  const opens = filtered.map((r) => r.Open);
  const highs = filtered.map((r) => r.High);
  const lows = filtered.map((r) => r.Low);
  const closes = filtered.map((r) => r.Close);
  const adjs = filtered.map((r) => r.AdjClose);
  const vols = filtered.map((r) => r.Volume);
  const retPct = filtered.map((r) => (r.LogReturn === null ? 0 : r.LogReturn * 100));
  const yUnit = currency !== "-" ? `Harga (${currency})` : "Harga";

  Plotly.react(
    "chartHistorical",
    [
      {
        x: dates,
        open: opens,
        high: highs,
        low: lows,
        close: closes,
        type: "candlestick",
        name: "OHLC",
        increasing: { line: { color: "#22c55e" } },
        decreasing: { line: { color: "#f43f5e" } },
        xaxis: "x",
        yaxis: "y",
      },
      {
        x: dates,
        y: adjs,
        type: "scatter",
        mode: "lines",
        line: { color: "#38bdf8", width: 1.6 },
        name: "Adj Close",
        xaxis: "x",
        yaxis: "y",
      },
      {
        x: dates,
        y: vols,
        type: "bar",
        marker: { color: "rgba(148, 163, 184, 0.5)" },
        name: "Volume",
        xaxis: "x",
        yaxis: "y2",
      },
      {
        x: dates,
        y: retPct,
        type: "scatter",
        mode: "lines",
        line: { color: "#14b8a6", width: 1.1 },
        name: "Log Return (%)",
        xaxis: "x",
        yaxis: "y3",
      },
    ],
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 52, r: 22, b: 44, l: 64 },
      hovermode: "x unified",
      legend: { orientation: "h", y: 1.09, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: {
        anchor: "y3",
        gridcolor: GRID_COLOR,
        rangeslider: { visible: true, thickness: 0.05 },
      },
      yaxis: { domain: [0.48, 1], title: yUnit, gridcolor: GRID_COLOR },
      yaxis2: { domain: [0.24, 0.43], title: "Volume", gridcolor: GRID_COLOR },
      yaxis3: { domain: [0, 0.19], title: "Return (%)", gridcolor: GRID_COLOR },
    },
    PLOT_CONFIG
  );

  // Sample 5 head + 5 tail
  const sampleSlice = [...rows.slice(0, 5), ...rows.slice(-5)];
  const sampleCols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"];
  const sampleRows = sampleSlice.map((r) => [
    r.Date,
    formatPrice(r.Open, currency),
    formatPrice(r.High, currency),
    formatPrice(r.Low, currency),
    formatPrice(r.Close, currency),
    formatPrice(r.AdjClose, currency),
    Math.round(r.Volume).toLocaleString("en-US"),
  ]);
  els.sampleDataTableWrap.innerHTML = renderHtmlTable(sampleCols, sampleRows);

  // Descriptive stats
  const adjAll = rows.map((r) => r.AdjClose);
  const retAll = rows.slice(1).map((r) => r.LogReturn);
  const adjSorted = Float64Array.from(adjAll).sort();
  const retSorted = Float64Array.from(retAll).sort();
  const adjMean = mean(adjAll);
  const adjStd = sampleStd(adjAll, adjMean);
  const retMean = mean(retAll);
  const retStd = sampleStd(retAll, retMean);

  const descCols = ["Statistik", "Adj Close", "Log Return (Harian)"];
  const descRows = [
    ["Jumlah Observasi", adjAll.length.toLocaleString("id-ID"), retAll.length.toLocaleString("id-ID")],
    ["Rata-rata", formatPrice(adjMean, currency), retMean.toFixed(6)],
    ["Simpangan Baku", formatPrice(adjStd, currency), retStd.toFixed(6)],
    ["Minimum", formatPrice(adjSorted[0], currency), retSorted[0].toFixed(6)],
    ["Kuartil 1 (25%)", formatPrice(quantile(adjSorted, 0.25), currency), quantile(retSorted, 0.25).toFixed(6)],
    ["Median (50%)", formatPrice(quantile(adjSorted, 0.5), currency), quantile(retSorted, 0.5).toFixed(6)],
    ["Kuartil 3 (75%)", formatPrice(quantile(adjSorted, 0.75), currency), quantile(retSorted, 0.75).toFixed(6)],
    ["Maksimum", formatPrice(adjSorted[adjSorted.length - 1], currency), retSorted[retSorted.length - 1].toFixed(6)],
  ];
  els.descStatsTableWrap.innerHTML = renderHtmlTable(descCols, descRows);
}

function renderTab3() {
  const { trainRows, testRows, params, diag } = state.lastResult;

  els.diagSkew.textContent = diag.skewness.toFixed(4);
  els.diagKurt.textContent = diag.excessKurtosis.toFixed(4);
  els.diagJbStat.textContent = diag.jbStat.toFixed(2);
  els.diagJbP.textContent = `p-value = ${diag.jbP < 0.0001 ? diag.jbP.toExponential(2) : diag.jbP.toFixed(4)}`;

  const isNormal = diag.jbP >= 0.05 && diag.adP >= 0.05;
  els.diagNormStatus.textContent = isNormal ? "Sesuai Normal" : "Tolak Normal (p<0.05)";
  els.diagNormSub.textContent = `Anderson-Darling A² = ${diag.adStat.toFixed(2)} (p = ${diag.adP < 0.0001 ? diag.adP.toExponential(2) : diag.adP.toFixed(4)})`;

  els.diagInterpretation.innerHTML =
    `<strong>Interpretasi Asumsi:</strong> ` +
    (diag.jbP < 0.05
      ? `Nilai Jarque-Bera (p = ${diag.jbP.toExponential(2)}) dan excess kurtosis (${diag.excessKurtosis.toFixed(2)}) menunjukkan return harian memiliki <strong>ekor gemuk (fat-tail)</strong> sehingga lonjakan ekstrem muncul lebih sering dari kurva Normal murni.`
      : `Distribusi log return cukup selaras dengan asumsi Normalitas (Jarque-Bera p >= 0.05).`);

  // Chart 1: Log return time-series + Histogram vs Normal PDF
  const rDates = trainRows.slice(1).map((r) => r.Date);
  const rVals = params.rTrain;
  const xMin = Math.min(...rVals);
  const xMax = Math.max(...rVals);
  const xs = [];
  const ysPdf = [];
  for (let i = 0; i <= 160; i++) {
    const x = xMin + ((xMax - xMin) * i) / 160;
    xs.push(x);
    ysPdf.push(normPdf((x - diag.mean) / diag.std) / diag.std);
  }

  Plotly.react(
    "chartReturnDist",
    [
      {
        x: rDates,
        y: rVals,
        type: "scatter",
        mode: "lines",
        line: { color: "#38bdf8", width: 1 },
        name: "Log Return Harian",
        xaxis: "x",
        yaxis: "y",
      },
      {
        x: rVals,
        type: "histogram",
        histnorm: "probability density",
        nbinsx: 50,
        marker: { color: "rgba(20, 184, 166, 0.65)", line: { color: "#0e1117", width: 0.4 } },
        name: "Sebaran Data Latih",
        xaxis: "x2",
        yaxis: "y2",
      },
      {
        x: xs,
        y: ysPdf,
        type: "scatter",
        mode: "lines",
        line: { color: "#f59e0b", width: 2.2 },
        name: "Kurva Normal Ideal",
        xaxis: "x2",
        yaxis: "y2",
      },
    ],
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 50, r: 16, b: 42, l: 58 },
      legend: { orientation: "h", y: 1.13, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: { domain: [0, 1], gridcolor: GRID_COLOR, anchor: "y" },
      yaxis: { domain: [0.58, 1], gridcolor: GRID_COLOR, title: "Log Return" },
      xaxis2: { domain: [0, 1], gridcolor: GRID_COLOR, anchor: "y2", title: "Log Return" },
      yaxis2: { domain: [0, 0.44], gridcolor: GRID_COLOR, title: "Kepadatan" },
    },
    PLOT_CONFIG
  );

  // Chart 2: QQ Plot + ACF r^2
  const qqX = Array.from(diag.qqTheoretical);
  const qqY = Array.from(diag.qqSample);
  const qBound = Math.max(Math.abs(qqX[0]), Math.abs(qqX[qqX.length - 1]));
  const lags = Array.from({ length: diag.acfR2.length }, (_, i) => i + 1);

  Plotly.react(
    "chartQqAcf",
    [
      {
        x: qqX,
        y: qqY,
        type: "scatter",
        mode: "markers",
        marker: { color: "#38bdf8", size: 4, opacity: 0.72 },
        name: "Kuantil Sampel (Z)",
        xaxis: "x",
        yaxis: "y",
      },
      {
        x: [-qBound, qBound],
        y: [-qBound, qBound],
        type: "scatter",
        mode: "lines",
        line: { color: "#f43f5e", width: 1.8, dash: "dash" },
        name: "Garis Normal 45°",
        xaxis: "x",
        yaxis: "y",
      },
      {
        x: lags,
        y: diag.acfR2,
        type: "bar",
        marker: { color: "#14b8a6" },
        name: "ACF r²",
        xaxis: "x2",
        yaxis: "y2",
      },
    ],
    {
      paper_bgcolor: PAPER_BG,
      plot_bgcolor: PLOT_BG,
      font: FONT_SPEC,
      margin: { t: 50, r: 16, b: 42, l: 58 },
      legend: { orientation: "h", y: 1.13, x: 0, xanchor: "left", font: { size: 11 } },
      xaxis: { domain: [0, 1], gridcolor: GRID_COLOR, anchor: "y", title: "Kuantil Teoritis Normal" },
      yaxis: { domain: [0.58, 1], gridcolor: GRID_COLOR, title: "QQ-Plot (Z)" },
      xaxis2: { domain: [0, 1], gridcolor: GRID_COLOR, anchor: "y2", title: "Lag (Hari)" },
      yaxis2: { domain: [0, 0.44], gridcolor: GRID_COLOR, title: "ACF r²" },
      shapes: [
        {
          type: "line",
          xref: "x2 domain",
          yref: "y2",
          x0: 0,
          x1: 1,
          y0: diag.confBound,
          y1: diag.confBound,
          line: { color: "#f43f5e", width: 1.3, dash: "dot" },
        },
        {
          type: "line",
          xref: "x2 domain",
          yref: "y2",
          x0: 0,
          x1: 1,
          y0: -diag.confBound,
          y1: -diag.confBound,
          line: { color: "#f43f5e", width: 1.3, dash: "dot" },
        },
      ],
    },
    PLOT_CONFIG
  );

  // Train vs Test return stats
  const rTest = testRows
    .map((r) => r.LogReturn)
    .filter((v) => v !== null && Number.isFinite(v));
  const testMean = mean(rTest);
  const testStd = sampleStd(rTest, testMean);
  const ttCols = ["Segmen Data", "Jumlah Observasi", "Mean Log Return", "Volatilitas Harian", "Volatilitas Tahunan"];
  const ttRows = [
    [
      "Data Latih (Train)",
      rVals.length.toLocaleString("id-ID"),
      params.rBar.toFixed(6),
      params.sigmaHat.toFixed(6),
      `${(params.sigmaHat * Math.sqrt(252) * 100).toFixed(2)}%`,
    ],
    [
      "Data Uji (Test)",
      rTest.length.toLocaleString("id-ID"),
      testMean.toFixed(6),
      testStd.toFixed(6),
      `${(testStd * Math.sqrt(252) * 100).toFixed(2)}%`,
    ],
  ];
  els.trainTestStatsTableWrap.innerHTML = renderHtmlTable(ttCols, ttRows);
}

function renderTab4() {
  const { bench, bootM, var95Pct, currency } = state.lastResult;
  const cols = ["Metode Simulasi", "MAE", "RMSE", "MAPE (%)"];
  const rows = [
    ["GBM Parametrik (Kurva Normal)", formatPrice(bench.gbmAll.mae, currency), formatPrice(bench.gbmAll.rmse, currency), `${bench.gbmAll.mape.toFixed(2)}%`],
    ["Historical Bootstrap (Empiris)", formatPrice(bootM.mae, currency), formatPrice(bootM.rmse, currency), `${bootM.mape.toFixed(2)}%`],
    ["Pembanding Naif (Tetap S0)", formatPrice(bench.naiveAll.mae, currency), formatPrice(bench.naiveAll.rmse, currency), `${bench.naiveAll.mape.toFixed(2)}%`],
  ];
  els.bootstrapTableWrap.innerHTML = renderHtmlTable(cols, rows);
  els.varAlert.innerHTML =
    `<strong>Nilai Risiko Harian (VaR 95%):</strong> Berdasarkan histori data latih, batas kerugian terburuk normal pada hari perdagangan (persentil ke-5) adalah <strong>${var95Pct.toFixed(2)}%</strong> dalam sehari.`;
}

function resizeVisibleCharts() {
  const activePanel = document.querySelector(".tab-panel.active");
  if (!activePanel || typeof Plotly === "undefined") return;
  activePanel.querySelectorAll(".chart-box").forEach((box) => {
    if (box.data) Plotly.Plots.resize(box);
  });
}

async function loadDefaultDataset() {
  try {
    clearError();
    els.summaryBanner.textContent = "Memuat data historis saham KO...";
    const resp = await fetch("/data/KO_2019_2026_daily.csv");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} saat memuat KO_2019_2026_daily.csv`);
    const csvText = await resp.text();
    const raw = parseCsvRows(csvText);
    const prepared = prepareStockData(raw);
    state.rawRows = raw;
    state.prepared = prepared;
    state.sourceLabel = "KO (Default 2019-2026)";
    state.currency = "USD";
    showWarnings(prepared.warnings);
    runPipeline();
  } catch (err) {
    showError(`Gagal memuat dataset default: ${err.message}`);
  }
}

async function fetchYahooDataset() {
  const selected = els.presetTicker.value;
  const ticker = (selected === "Custom" ? els.customTickerInput.value : selected).trim().toUpperCase();
  const start = els.startDateInput.value;
  const end = els.endDateInput.value;

  if (!ticker) {
    showError("Masukkan kode ticker saham terlebih dahulu.");
    return;
  }

  clearError();
  els.fetchYahooBtn.disabled = true;
  els.yahooStatus.innerHTML = `<span class="spinner"></span> Mengambil data ${esc(ticker)}...`;

  try {
    const qs = new URLSearchParams({ ticker, start, end });
    const resp = await fetch(`/api/yahoo?${qs.toString()}`);
    const payload = await resp.json();
    if (!resp.ok) {
      throw new Error(payload?.error || `Gagal memuat data ${ticker}`);
    }
    const prepared = prepareStockData(payload.rows);
    state.rawRows = payload.rows;
    state.prepared = prepared;
    state.sourceLabel = `${payload.ticker} (Yahoo Finance)`;
    state.currency =
      payload.currency === "IDR" || payload.currency === "USD"
        ? payload.currency
        : detectCurrency(payload.ticker);
    els.yahooStatus.textContent = `Berhasil memuat ${prepared.rows.length} baris untuk ${payload.ticker}.`;
    showWarnings(prepared.warnings);
    runPipeline();
  } catch (err) {
    els.yahooStatus.textContent = "";
    showError(err.message);
  } finally {
    els.fetchYahooBtn.disabled = false;
  }
}

function handleCsvUpload(file) {
  if (!file) return;
  els.csvFileName.textContent = `Dipilih: ${file.name}`;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      clearError();
      const raw = parseCsvRows(reader.result);
      const prepared = prepareStockData(raw);
      state.rawRows = raw;
      state.prepared = prepared;
      state.sourceLabel = `${file.name} (Upload CSV)`;
      state.currency = detectCurrency("", file.name);
      showWarnings(prepared.warnings);
      runPipeline();
    } catch (err) {
      showError(`Gagal memproses file CSV: ${err.message}`);
    }
  };
  reader.readAsText(file);
}

function wireEvents() {
  els.openSidebarBtn.addEventListener("click", () => els.sidebar.classList.add("open"));
  els.closeSidebarBtn.addEventListener("click", () => els.sidebar.classList.remove("open"));

  els.sourceRadios.forEach((radio) => {
    radio.addEventListener("change", () => {
      const mode = radio.value;
      els.sourceCards.forEach((card) => {
        card.classList.toggle("active", card.querySelector("input").value === mode);
      });
      els.yahooPanel.classList.toggle("hidden", mode !== "yahoo");
      els.csvPanel.classList.toggle("hidden", mode !== "csv");
      if (mode === "default") {
        loadDefaultDataset();
      }
    });
  });

  els.presetTicker.addEventListener("change", () => {
    els.customTickerWrap.classList.toggle("hidden", els.presetTicker.value !== "Custom");
  });

  els.fetchYahooBtn.addEventListener("click", fetchYahooDataset);

  els.csvFileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleCsvUpload(e.target.files[0]);
  });

  let debounceId = null;
  function scheduleRerun() {
    els.trainPctLabel.textContent = `${els.trainPctSlider.value}%`;
    els.nSimLabel.textContent = els.nSimSlider.value;
    els.sampleShowLabel.textContent = els.sampleShowSlider.value;
    clearTimeout(debounceId);
    debounceId = setTimeout(runPipeline, 90);
  }

  [els.trainPctSlider, els.nSimSlider, els.seedInput, els.sampleShowSlider].forEach((el) => {
    el.addEventListener("input", scheduleRerun);
  });

  els.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      els.tabButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      els.tabPanels.forEach((p) => p.classList.toggle("active", p.id === target));
      setTimeout(resizeVisibleCharts, 30);
    });
  });

  els.histRangeGroup.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.histRangeGroup.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.histRange = btn.dataset.range;
      if (state.lastResult) renderTab2();
    });
  });

  els.runSeedSensBtn.addEventListener("click", async () => {
    if (!state.lastResult) return;
    const runId = ++state.seedSensRunId;
    els.runSeedSensBtn.disabled = true;
    els.runSeedSensBtn.innerHTML = `<span class="spinner"></span> Menguji 0 / 100 seed...`;
    try {
      const { params, testPrices, nSim } = state.lastResult;
      const sens = await evaluateSeedSensitivityAsync(
        params.s0,
        params.muHat,
        params.sigmaHat,
        testPrices,
        nSim,
        100,
        {
          batchSize: 1,
          shouldAbort: () => state.seedSensRunId !== runId,
          onProgress: (done, total) => {
            if (state.seedSensRunId === runId) {
              els.runSeedSensBtn.innerHTML = `<span class="spinner"></span> Menguji ${done} / ${total} seed...`;
            }
          },
        }
      );
      if (!sens || state.seedSensRunId !== runId) return;

      els.seedSensOutput.classList.remove("hidden");
      els.seedSensAlert.innerHTML =
        `<strong>Hasil Sensitivitas 100 Seed:</strong> Pada 20 hari pertama, MAPE bergerak di rentang <strong>${sens.m20Min.toFixed(2)}% &ndash; ${sens.m20Max.toFixed(2)}%</strong> (rata-rata ${sens.m20Mean.toFixed(2)}%). Untuk keseluruhan periode uji, rata-rata MAPE = <strong>${sens.mAllMean.toFixed(2)}%</strong>.`;

      Plotly.react(
        "chartSeedSens",
        [
          {
            x: sens.mapeAllList,
            type: "histogram",
            nbinsx: 20,
            marker: { color: "#14b8a6", line: { color: "#0e1117", width: 0.6 } },
            name: "Sebaran MAPE (%)",
          },
        ],
        {
          paper_bgcolor: PAPER_BG,
          plot_bgcolor: PLOT_BG,
          font: FONT_SPEC,
          margin: { t: 24, r: 16, b: 42, l: 56 },
          xaxis: { gridcolor: GRID_COLOR, title: "MAPE Periode Uji Penuh (%)" },
          yaxis: { gridcolor: GRID_COLOR, title: "Jumlah Seed" },
        },
        PLOT_CONFIG
      );
    } finally {
      if (state.seedSensRunId === runId) {
        els.runSeedSensBtn.disabled = false;
        els.runSeedSensBtn.textContent = "Jalankan Uji Sensitivitas 100 Seed";
      }
    }
  });

  window.addEventListener("resize", resizeVisibleCharts);
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  loadDefaultDataset();
});
