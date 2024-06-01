"""EWMA statistical process control charts and AR(p) time-series forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np


def generate_process_stream(
    n_steps: int = 160,
    n_sensors: int = 8,
    true_latent_dim: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate correlated sensor telemetry with a low-rank manifold and injected anomalies."""
    rng = np.random.default_rng(seed)

    # Latent AR(1) drivers + sinusoidal cycle
    t = np.arange(n_steps, dtype=float)
    latents = np.zeros((n_steps, true_latent_dim), dtype=float)
    for d in range(true_latent_dim):
        phase = d * 1.2
        eps = rng.normal(0.0, 0.35, size=n_steps)
        series = np.zeros(n_steps, dtype=float)
        for i in range(1, n_steps):
            series[i] = 0.65 * series[i - 1] + 0.4 * np.sin(0.18 * t[i] + phase) + eps[i]
        latents[:, d] = series

    loadings = rng.normal(0.0, 1.0, size=(true_latent_dim, n_sensors))
    sensors = latents @ loadings + rng.normal(0.0, 0.12, size=(n_steps, n_sensors))

    # Primary monitored KPI stream (AR(1) + baseline mean 50.0 + anomalies at indices 95..104, 138)
    signal = np.zeros(n_steps, dtype=float)
    noise = rng.normal(0.0, 0.75, size=n_steps)
    for i in range(1, n_steps):
        signal[i] = 0.55 * signal[i - 1] + noise[i]
    signal += 50.0

    # Inject sustained mean shift and single spike anomaly
    injected_indices = list(range(96, 106)) + [138]
    signal[96:106] += 3.2
    signal[138] += 4.6

    return {
        "t": t.astype(int).tolist(),
        "signal": np.round(signal, 3).tolist(),
        "sensors": sensors,
        "injected_anomalies": injected_indices,
    }


def compute_ewma_chart(
    signal: list[float] | np.ndarray,
    lam: float = 0.25,
    sigma_mult: float = 2.7,
    baseline_end: int = 60,
) -> dict[str, Any]:
    """Compute EWMA smoothed statistic and exact time-varying UCL/LCL limits."""
    arr = np.asarray(signal, dtype=float)
    base = arr[:baseline_end]
    mu0 = float(np.mean(base))
    sigma0 = float(np.std(base, ddof=1)) or 1.0

    n = len(arr)
    ewma = np.zeros(n, dtype=float)
    ucl = np.zeros(n, dtype=float)
    lcl = np.zeros(n, dtype=float)
    z = mu0

    for i in range(n):
        z = lam * arr[i] + (1.0 - lam) * z
        ewma[i] = z
        factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * (i + 1))))
        width = sigma_mult * sigma0 * factor
        ucl[i] = mu0 + width
        lcl[i] = mu0 - width

    anomalies = [int(i) for i in range(n) if ewma[i] > ucl[i] or ewma[i] < lcl[i]]
    return {
        "mu0": round(mu0, 3),
        "sigma0": round(sigma0, 3),
        "lam": lam,
        "sigma_mult": sigma_mult,
        "ewma": np.round(ewma, 3).tolist(),
        "ucl": np.round(ucl, 3).tolist(),
        "lcl": np.round(lcl, 3).tolist(),
        "anomalies": anomalies,
    }


def ar_forecast(
    signal: list[float] | np.ndarray,
    order: int = 3,
    train_end: int = 80,
) -> dict[str, Any]:
    """Fit AR(order) via OLS on baseline window and produce 1-step forecasts."""
    arr = np.asarray(signal, dtype=float)
    if train_end <= order + 5 or train_end >= len(arr):
        raise ValueError("Invalid train_end for AR order")

    X_rows = []
    y_rows = []
    for i in range(order, train_end):
        X_rows.append([1.0, *arr[i - order : i][::-1]])
        y_rows.append(arr[i])

    X_mat = np.asarray(X_rows, dtype=float)
    y_vec = np.asarray(y_rows, dtype=float)
    coeffs, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)

    preds = np.full(len(arr), np.nan, dtype=float)
    for i in range(order, len(arr)):
        feats = np.asarray([1.0, *arr[i - order : i][::-1]], dtype=float)
        preds[i] = float(feats @ coeffs)

    eval_slice = slice(train_end, 96)  # Clean pre-shift test window
    err = arr[eval_slice] - preds[eval_slice]
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))

    return {
        "order": order,
        "train_end": train_end,
        "coefficients": [round(float(c), 4) for c in coeffs],
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "predictions": [None if np.isnan(v) else round(float(v), 3) for v in preds],
    }
