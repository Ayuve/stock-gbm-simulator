import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { SeedSequence, PCG64, defaultRng } from "../public/numpy-rng.js";
import {
  parseCsvRows,
  prepareStockData,
  estimateGbmParams,
  runGbmSimulation,
  summarizeSimulation,
  evaluateBenchmarks,
  evaluateSeedSensitivityAsync,
  mean,
  quantile,
} from "../public/gbm-engine.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

const SEEDS = [1, 42, 100];
const N_NORMALS = 250000;
const N_RAW64 = 1000;
const ZIG_NOR_R = 3.6541528853610088;

const pyCode = `
import json, numpy as np
out = {}
for s in ${JSON.stringify(SEEDS)}:
    pcg = np.random.PCG64(s)
    st = pcg.state['state']
    raw_rng = np.random.PCG64(s)
    raw64 = [str(int(x)) for x in raw_rng.random_raw(${N_RAW64})]
    gen = np.random.default_rng(s)
    z = gen.normal(0.0, 1.0, size=${N_NORMALS})
    out[str(s)] = {
        "pcg_state": str(st["state"]),
        "pcg_inc": str(st["inc"]),
        "raw64": raw64,
        "z_hex": z.astype("<f8").tobytes().hex(),
    }
print(json.dumps(out))
`;

const py = spawnSync("python", ["-c", pyCode], {
  encoding: "utf8",
  maxBuffer: 64 * 1024 * 1024,
});
if (py.status !== 0) {
  throw new Error(`Python execution failed: ${py.stderr}`);
}
const ref = JSON.parse(py.stdout);

const rngResults = [];
for (const seed of SEEDS) {
  const entry = ref[String(seed)];
  const ss = new SeedSequence(seed);
  const words64 = ss.generateState(4, "uint64");
  assert.equal(words64.length, 4);

  const pcg = new PCG64(seed);
  assert.equal(pcg.state.toString(), entry.pcg_state, `PCG64 init state mismatch (seed=${seed})`);
  assert.equal(pcg.inc.toString(), entry.pcg_inc, `PCG64 init inc mismatch (seed=${seed})`);

  for (let i = 0; i < N_RAW64; i++) {
    assert.equal(pcg.next64BigInt().toString(), entry.raw64[i], `PCG64 raw64[${i}] mismatch`);
  }

  const pyBuf = Buffer.from(entry.z_hex, "hex");
  const pyF64 = new Float64Array(pyBuf.buffer, pyBuf.byteOffset, N_NORMALS);

  const rng = defaultRng(seed);
  const jsF64 = new Float64Array(N_NORMALS);
  const t0 = performance.now();
  rng.fillStandardNormal(jsF64);
  const elapsedMs = performance.now() - t0;

  let exact = 0;
  let tailHits = 0;
  let maxAbsDiff = 0;
  for (let i = 0; i < N_NORMALS; i++) {
    if (Math.abs(pyF64[i]) > ZIG_NOR_R) tailHits++;
    if (jsF64[i] === pyF64[i]) {
      exact++;
    } else {
      const diff = Math.abs(jsF64[i] - pyF64[i]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      assert.ok(diff <= 1e-15, `Normal sample mismatch > 1e-15 at seed=${seed} i=${i}: ${jsF64[i]} vs ${pyF64[i]}`);
    }
  }
  assert.ok(tailHits >= 40, `Expected enough Ziggurat tail hits, got ${tailHits}`);

  rngResults.push({
    seed,
    samples: N_NORMALS,
    tailHits,
    exactBitMatches: exact,
    diffGtZeroCount: N_NORMALS - exact,
    maxAbsDiff,
    elapsedMs: Number(elapsedMs.toFixed(1)),
  });
}

// 2. Verify KO 80/20 GBM simulation (1000 scenarios, seed=42)
const koCsv = fs.readFileSync(path.join(rootDir, "public/data/KO_2019_2026_daily.csv"), "utf8");
const { rows } = prepareStockData(parseCsvRows(koCsv));
const split = Math.floor(rows.length * 0.8);
const train = rows.slice(0, split);
const test = rows.slice(split);

const params = estimateGbmParams(train);
const testPrices = Float64Array.from(test, (r) => r.AdjClose);
const testDates = test.map((r) => r.Date);
const paths = runGbmSimulation(params.s0, params.muHat, params.sigmaHat, test.length, 1000, 42);
const summary = summarizeSimulation(paths, testPrices, params.s0, params.muHat, params.sigmaHat);
const bench = evaluateBenchmarks(testPrices, summary.median, params.s0, testDates);

const endPrices = Array.from(summary.finalDist);
const endMean = mean(endPrices);
const endMedian = quantile(endPrices, 0.5);
const endCiLow = quantile(endPrices, 0.025);
const endCiHigh = quantile(endPrices, 0.975);

assert.equal(bench.gbm20.mape.toFixed(2), "1.65");
assert.equal(bench.gbmAll.mape.toFixed(2), "8.26");
assert.equal(bench.gbm20.mae.toFixed(4), "1.0954");
assert.equal(bench.gbmAll.mae.toFixed(4), "6.8796");
assert.equal(bench.gbm20.rmse.toFixed(4), "1.2647");
assert.equal(bench.gbmAll.rmse.toFixed(4), "9.1874");
assert.equal(endMean.toFixed(2), "77.66");
assert.equal(endMedian.toFixed(2), "75.06");
assert.equal(endCiLow.toFixed(2), "46.25");
assert.equal(endCiHigh.toFixed(2), "120.36");

// 3. Smoke-check async chunked sensitivity runner (progress + non-blocking)
let progressCalls = 0;
const sens = await evaluateSeedSensitivityAsync(params.s0, params.muHat, params.sigmaHat, testPrices, 1000, 6, {
  batchSize: 2,
  onProgress: () => {
    progressCalls++;
  },
});
assert.equal(progressCalls, 3);
assert.equal(sens.mapeAllList.length, 6);

console.log(
  JSON.stringify(
    {
      ok: true,
      rngResults,
      koSeed42Targets: {
        mape20: Number(bench.gbm20.mape.toFixed(2)),
        mape352: Number(bench.gbmAll.mape.toFixed(2)),
        mae20: Number(bench.gbm20.mae.toFixed(4)),
        mae352: Number(bench.gbmAll.mae.toFixed(4)),
        rmse20: Number(bench.gbm20.rmse.toFixed(4)),
        rmse352: Number(bench.gbmAll.rmse.toFixed(4)),
        day352Mean: Number(endMean.toFixed(2)),
        day352Median: Number(endMedian.toFixed(2)),
        day352CiLow: Number(endCiLow.toFixed(2)),
        day352CiHigh: Number(endCiHigh.toFixed(2)),
      },
      asyncBatchSmoke: { seedsTested: 6, progressCallbacks: progressCalls },
    },
    null,
    2
  )
);
