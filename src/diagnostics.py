"""Statistical diagnostics, error metrics, naive baseline, and seed sensitivity."""

from __future__ import annotations

from typing import Dict, Any, Tuple, List, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .gbm import run_gbm_simulation


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return MAE, RMSE, and MAPE (%) between actual and predicted prices."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_t - y_p)))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    mape = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)
    return mae, rmse, mape


def acf_manual(x: np.ndarray | pd.Series, nlags: int = 20) -> np.ndarray:
    """Compute sample autocorrelation function for lags 1..nlags."""
    arr = np.asarray(x, dtype=float)
    arr = arr - np.mean(arr)
    denom = float(np.sum(arr * arr))
    if denom == 0.0:
        return np.zeros(nlags, dtype=float)
    return np.array([np.sum(arr[k:] * arr[:-k]) / denom for k in range(1, nlags + 1)], dtype=float)


def test_normality_and_acf(log_ret: pd.Series, nlags: int = 20) -> Dict[str, Any]:
    """Run normality tests (JB, Shapiro-Wilk) and autocorrelation on r_t and r_t^2."""
    r = log_ret.dropna()
    jb_stat, jb_p = stats.jarque_bera(r)

    shapiro_note = ""
    if len(r) <= 5000:
        sw_stat, sw_p = stats.shapiro(r)
    else:
        sw_stat, sw_p = stats.shapiro(r.iloc[-5000:])
        shapiro_note = (
            f"Jumlah data ({len(r)}) > 5.000: Shapiro-Wilk dihitung pada 5.000 observasi terakhir; "
            "gunakan Jarque-Bera sebagai acuan utama."
        )

    acf_r = acf_manual(r, nlags)
    acf_r2 = acf_manual(r ** 2, nlags)
    conf_bound = float(1.96 / np.sqrt(len(r)))

    return {
        "n": int(len(r)),
        "mean": float(r.mean()),
        "std": float(r.std(ddof=1)),
        "skewness": float(r.skew()),
        "excess_kurtosis": float(r.kurtosis()),
        "jb_stat": float(jb_stat),
        "jb_p": float(jb_p),
        "sw_stat": float(sw_stat),
        "sw_p": float(sw_p),
        "shapiro_note": shapiro_note,
        "acf_r": acf_r,
        "acf_r2": acf_r2,
        "conf_bound": conf_bound,
    }


def evaluate_benchmarks(
    actual: np.ndarray,
    sim_median: np.ndarray,
    S0: float,
    test_dates: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate GBM median vs naive baseline across 20-day, full-horizon, and sub-periods."""
    h_full = len(actual)
    naive = np.full(h_full, S0, dtype=float)
    k = min(20, h_full)

    mae_20, rmse_20, mape_20 = compute_metrics(actual[:k], sim_median[:k])
    mae_all, rmse_all, mape_all = compute_metrics(actual, sim_median)
    n_mae_20, n_rmse_20, n_mape_20 = compute_metrics(actual[:k], naive[:k])
    n_mae_all, n_rmse_all, n_mape_all = compute_metrics(actual, naive)

    eval_table = pd.DataFrame([
        {"Model": "Median Simulasi GBM", "Horizon": f"{k} Hari Pertama", "MAE (USD)": round(mae_20, 4), "RMSE (USD)": round(rmse_20, 4), "MAPE (%)": round(mape_20, 4)},
        {"Model": "Pembanding Naif (Tetap S0)", "Horizon": f"{k} Hari Pertama", "MAE (USD)": round(n_mae_20, 4), "RMSE (USD)": round(n_rmse_20, 4), "MAPE (%)": round(n_mape_20, 4)},
        {"Model": "Median Simulasi GBM", "Horizon": f"Seluruh Uji ({h_full} Hari)", "MAE (USD)": round(mae_all, 4), "RMSE (USD)": round(rmse_all, 4), "MAPE (%)": round(mape_all, 4)},
        {"Model": "Pembanding Naif (Tetap S0)", "Horizon": f"Seluruh Uji ({h_full} Hari)", "MAE (USD)": round(n_mae_all, 4), "RMSE (USD)": round(n_rmse_all, 4), "MAPE (%)": round(n_mape_all, 4)},
    ])

    # Dynamic sub-periods that always match test length cleanly
    raw_bounds = [(0, 60), (60, 120), (120, 252), (252, h_full)]
    period_rows: List[Dict[str, Any]] = []
    dates_s = pd.to_datetime(test_dates)
    for a, b in raw_bounds:
        if a >= h_full:
            continue
        end = min(b, h_full)
        if end <= a:
            continue
        p_mae, p_rmse, p_mape = compute_metrics(actual[a:end], sim_median[a:end])
        period_rows.append({
            "Periode": f"Hari {a + 1} - {end}",
            "Rentang Tanggal": f"{dates_s[a].date()} s.d. {dates_s[end - 1].date()}",
            "MAE": round(p_mae, 2),
            "RMSE": round(p_rmse, 2),
            "MAPE (%)": round(p_mape, 2),
        })

    return {
        "eval_table": eval_table,
        "period_table": pd.DataFrame(period_rows),
        "mae_20": mae_20,
        "rmse_20": rmse_20,
        "mape_20": mape_20,
        "mae_all": mae_all,
        "rmse_all": rmse_all,
        "mape_all": mape_all,
    }


def evaluate_seed_sensitivity(
    S0: float,
    mu_hat: float,
    sigma_hat: float,
    actual: np.ndarray,
    n_sim: int = 1000,
    seeds: Iterable[int] = range(1, 101),
    dt: float = 1.0,
) -> Dict[str, Any]:
    """Measure MAPE variation across multiple random seeds."""
    h_full = len(actual)
    k = min(20, h_full)
    results = []
    for sd in seeds:
        sim_p = run_gbm_simulation(S0, mu_hat, sigma_hat, h_full, n_sim=n_sim, seed=sd, dt=dt)[1:, :]
        med = np.median(sim_p, axis=1)
        m20 = compute_metrics(actual[:k], med[:k])[2]
        mall = compute_metrics(actual, med)[2]
        results.append((m20, mall))

    arr = np.asarray(results, dtype=float)
    return {
        "mape_20_min": float(arr[:, 0].min()),
        "mape_20_mean": float(arr[:, 0].mean()),
        "mape_20_max": float(arr[:, 0].max()),
        "mape_all_min": float(arr[:, 1].min()),
        "mape_all_mean": float(arr[:, 1].mean()),
        "mape_all_max": float(arr[:, 1].max()),
        "raw": arr,
    }
