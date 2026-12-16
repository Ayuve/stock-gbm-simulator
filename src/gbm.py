"""Geometric Brownian Motion parameter estimation and Monte Carlo simulation."""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd


def estimate_gbm_params(train_df: pd.DataFrame, dt: float = 1.0) -> Dict[str, Any]:
    """Estimate daily and annualized GBM parameters strictly from training data."""
    r_train = train_df["Log_Return"].dropna()
    r_bar = float(r_train.mean())
    sigma_hat = float(r_train.std(ddof=1))
    mu_hat = float(r_bar + 0.5 * (sigma_hat ** 2))
    s0 = float(train_df["Adj Close"].iloc[-1])

    return {
        "n_train_returns": int(len(r_train)),
        "r_bar": r_bar,
        "sigma_hat": sigma_hat,
        "mu_hat": mu_hat,
        "S0": s0,
        "dt": float(dt),
        "r_annual_pct": r_bar * 252.0 * 100.0,
        "sigma_annual_pct": sigma_hat * np.sqrt(252.0) * 100.0,
        "mu_annual_pct": mu_hat * 252.0 * 100.0,
    }


def run_gbm_simulation(
    S0: float,
    mu: float,
    sigma: float,
    horizon: int,
    n_sim: int = 1000,
    seed: int = 42,
    dt: float = 1.0,
) -> np.ndarray:
    """Simulate Monte Carlo price paths under exact discrete Geometric Brownian Motion."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(horizon, n_sim))
    daily_factors = np.exp((mu - 0.5 * (sigma ** 2)) * dt + sigma * np.sqrt(dt) * z)
    paths = np.zeros((horizon + 1, n_sim), dtype=float)
    paths[0, :] = S0
    paths[1:, :] = S0 * np.cumprod(daily_factors, axis=0)
    return paths


def summarize_simulation(
    paths: np.ndarray,
    test_df: pd.DataFrame,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute trajectory summaries, theoretical anchors, coverage, and daily APE."""
    sim_prices = paths[1:, :]
    horizon = sim_prices.shape[0]
    actual = test_df["Adj Close"].to_numpy()[:horizon]
    dates_test = test_df["Date"].to_numpy()[:horizon]

    sim_mean = np.mean(sim_prices, axis=1)
    sim_median = np.median(sim_prices, axis=1)
    ci_low = np.percentile(sim_prices, 2.5, axis=1)
    ci_high = np.percentile(sim_prices, 97.5, axis=1)

    coverage_95 = float(np.mean((actual >= ci_low) & (actual <= ci_high)) * 100.0)
    coverage_20 = float(np.mean((actual[:20] >= ci_low[:20]) & (actual[:20] <= ci_high[:20])) * 100.0)
    final_percentile = float(np.mean(sim_prices[-1, :] < actual[-1]) * 100.0)
    ape_daily = np.abs((actual - sim_median) / actual) * 100.0

    s0 = params["S0"]
    mean_theoretical = float(s0 * np.exp(params["mu_hat"] * horizon))
    median_theoretical = float(s0 * np.exp((params["mu_hat"] - 0.5 * (params["sigma_hat"] ** 2)) * horizon))

    return {
        "sim_prices": sim_prices,
        "sim_mean": sim_mean,
        "sim_median": sim_median,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "actual": actual,
        "dates_test": dates_test,
        "coverage_95": coverage_95,
        "coverage_20": coverage_20,
        "final_percentile": final_percentile,
        "ape_daily": ape_daily,
        "mean_theoretical_end": mean_theoretical,
        "median_theoretical_end": median_theoretical,
    }


def run_historical_bootstrap_simulation(
    S0: float,
    r_train: pd.Series,
    horizon: int,
    n_sim: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Resample empirical training log returns to capture fat tails without normality assumption."""
    rng = np.random.default_rng(seed)
    emp = r_train.dropna().to_numpy()
    sampled_r = rng.choice(emp, size=(horizon, n_sim), replace=True)
    paths = np.zeros((horizon + 1, n_sim), dtype=float)
    paths[0, :] = S0
    paths[1:, :] = S0 * np.cumprod(np.exp(sampled_r), axis=0)
    return paths
