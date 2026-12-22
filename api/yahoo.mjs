/**
 * Vercel Node.js serverless endpoint: /api/yahoo
 * Fetches daily OHLCV + Adjusted Close data from Yahoo Finance Chart API.
 * Query params:
 *   - ticker: e.g. KO, AAPL, BBCA.JK
 *   - start: YYYY-MM-DD (default 2019-12-01)
 *   - end:   YYYY-MM-DD (default today)
 */

const VALID_TICKER = /^[A-Za-z0-9.^=\-_]{1,20}$/;

function toUnixSeconds(dateStr, fallback) {
  if (!dateStr || !/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) {
    return fallback;
  }
  const ms = Date.parse(`${dateStr}T00:00:00Z`);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : fallback;
}

function formatExchangeDate(unixSec, gmtoffsetSec) {
  const localMs = (unixSec + (gmtoffsetSec || 0)) * 1000;
  return new Date(localMs).toISOString().slice(0, 10);
}

async function fetchYahooChart(ticker, period1, period2) {
  const hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"];
  const params = new URLSearchParams({
    period1: String(period1),
    period2: String(period2),
    interval: "1d",
    events: "div,splits",
    includeAdjustedClose: "true",
  });

  let lastError = null;
  for (const host of hosts) {
    const url = `https://${host}/v8/finance/chart/${encodeURIComponent(ticker)}?${params.toString()}`;
    try {
      const resp = await fetch(url, {
        headers: {
          "User-Agent":
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
          Accept: "application/json",
        },
        signal: AbortSignal.timeout(12000),
      });
      if (!resp.ok) {
        lastError = new Error(`Yahoo Finance HTTP ${resp.status}`);
        continue;
      }
      const payload = await resp.json();
      if (payload?.chart?.error) {
        lastError = new Error(payload.chart.error.description || "Yahoo Finance returned error");
        continue;
      }
      const result = payload?.chart?.result?.[0];
      if (!result || !Array.isArray(result.timestamp)) {
        lastError = new Error(`Data tidak ditemukan untuk ticker '${ticker}'.`);
        continue;
      }
      return result;
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError || new Error("Gagal mengambil data dari Yahoo Finance.");
}

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }
  if (req.method !== "GET") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  const reqUrl = new URL(req.url, "http://localhost");
  const rawTicker = (req.query?.ticker || reqUrl.searchParams.get("ticker") || "KO").trim().toUpperCase();
  if (!VALID_TICKER.test(rawTicker)) {
    return res.status(400).json({ error: "Format ticker tidak valid." });
  }

  const startStr = (req.query?.start || reqUrl.searchParams.get("start") || "2019-12-01").trim();
  const endStr = (req.query?.end || reqUrl.searchParams.get("end") || "").trim();

  const defaultStart = Math.floor(Date.parse("2019-12-01T00:00:00Z") / 1000);
  const nowSec = Math.floor(Date.now() / 1000);
  const period1 = toUnixSeconds(startStr, defaultStart);
  // Add 1 day so end date is inclusive, matching yfinance.download semantics
  const parsedEnd = toUnixSeconds(endStr, nowSec);
  const period2 = Math.min(parsedEnd + 86400, nowSec + 86400);

  if (period1 >= period2) {
    return res.status(400).json({ error: "Tanggal mulai harus lebih awal dari tanggal akhir." });
  }

  try {
    const result = await fetchYahooChart(rawTicker, period1, period2);
    const meta = result.meta || {};
    const timestamps = result.timestamp || [];
    const quote = result.indicators?.quote?.[0] || {};
    const opens = quote.open || [];
    const highs = quote.high || [];
    const lows = quote.low || [];
    const closes = quote.close || [];
    const volumes = quote.volume || [];
    const adjcloses = result.indicators?.adjclose?.[0]?.adjclose || closes;
    const gmtoffset = Number.isFinite(meta.gmtoffset) ? meta.gmtoffset : 0;

    const byDate = new Map();
    for (let i = 0; i < timestamps.length; i++) {
      const ts = timestamps[i];
      if (!Number.isFinite(ts)) continue;
      const closeVal = Number(closes[i]);
      const adjVal = Number(adjcloses[i] ?? closes[i]);
      const refPrice = Number.isFinite(adjVal) && adjVal > 0 ? adjVal : closeVal;
      if (!Number.isFinite(refPrice) || refPrice <= 0) continue;

      const safeClose = Number.isFinite(closeVal) && closeVal > 0 ? closeVal : refPrice;
      const openVal = Number.isFinite(Number(opens[i])) ? Number(opens[i]) : safeClose;
      const highVal = Number.isFinite(Number(highs[i])) ? Number(highs[i]) : safeClose;
      const lowVal = Number.isFinite(Number(lows[i])) ? Number(lows[i]) : safeClose;
      const volVal = Number.isFinite(Number(volumes[i])) ? Number(volumes[i]) : 0;

      const dateStr = formatExchangeDate(ts, gmtoffset);
      if (dateStr < startStr || (endStr && dateStr > endStr)) continue;

      byDate.set(dateStr, {
        Date: dateStr,
        Open: Number(openVal.toFixed(6)),
        High: Number(highVal.toFixed(6)),
        Low: Number(lowVal.toFixed(6)),
        Close: Number(safeClose.toFixed(6)),
        "Adj Close": Number(refPrice.toFixed(6)),
        Volume: Math.round(volVal),
      });
    }

    const rows = Array.from(byDate.values()).sort((a, b) => a.Date.localeCompare(b.Date));
    if (rows.length === 0) {
      return res.status(404).json({
        error: `Tidak ada data historis valid untuk '${rawTicker}' pada rentang tanggal tersebut.`,
      });
    }

    res.setHeader("Cache-Control", "s-maxage=3600, stale-while-revalidate=86400");
    return res.status(200).json({
      ticker: rawTicker,
      currency: meta.currency || null,
      exchangeName: meta.exchangeName || null,
      count: rows.length,
      rows,
    });
  } catch (err) {
    return res.status(502).json({
      error: err?.message || `Gagal mengambil data Yahoo Finance untuk '${rawTicker}'.`,
    });
  }
}
