"""Tests for EWMA control charts, AR(p) forecasting, PCA/MLE dim, and bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path

from ts_dim_toolkit.cli import main
from ts_dim_toolkit.dimensionality import (
    bootstrap_ci,
    estimate_intrinsic_dim_mle,
    pca_intrinsic_dim,
)
from ts_dim_toolkit.timeseries import (
    ar_forecast,
    compute_ewma_chart,
    generate_process_stream,
)


def test_ewma_detects_injected_shift() -> None:
    stream = generate_process_stream(seed=42)
    ewma = compute_ewma_chart(stream["signal"], lam=0.25, sigma_mult=2.7)
    detected = set(ewma["anomalies"])
    assert any(idx in detected for idx in range(96, 108))
    assert ewma["mu0"] > 48.0


def test_ar_forecast_runs_on_clean_window() -> None:
    stream = generate_process_stream(seed=42)
    ar = ar_forecast(stream["signal"], order=3, train_end=80)
    assert ar["test_rmse"] < 2.0
    assert len(ar["coefficients"]) == 4


def test_pca_and_mle_recover_low_intrinsic_dimension() -> None:
    stream = generate_process_stream(n_steps=160, n_sensors=8, true_latent_dim=2, seed=42)
    pca = pca_intrinsic_dim(stream["sensors"], variance_threshold=0.90)
    assert pca["intrinsic_dim_variance"] <= 3
    assert pca["intrinsic_dim_kaiser"] == 2

    mle_dim = estimate_intrinsic_dim_mle(stream["sensors"], k=8)
    assert 1.5 <= mle_dim <= 3.5


def test_bootstrap_ci_brackets_sample_mean_and_cli_exports(tmp_path: Path) -> None:
    stream = generate_process_stream(seed=42)
    boot = bootstrap_ci(stream["signal"][:60], n_resamples=400, seed=42)
    assert boot["ci_low"] < boot["sample_mean"] < boot["ci_high"]

    out_json = tmp_path / "dashboard.json"
    assert main(["export-dashboard", "--out", str(out_json)]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["signal"]) == 160
    assert len(payload["pca"]["explained_ratio"]) == 8
