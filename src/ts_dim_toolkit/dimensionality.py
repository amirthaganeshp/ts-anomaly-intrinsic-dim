"""PCA intrinsic dimensionality, k-NN MLE estimation, and nonparametric bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np


def pca_intrinsic_dim(
    sensors: np.ndarray,
    variance_threshold: float = 0.90,
) -> dict[str, Any]:
    """Compute standardized PCA explained variance spectrum and intrinsic dimension."""
    X = np.asarray(sensors, dtype=float)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0, ddof=1)
    std[std == 0] = 1.0
    Z = (X - mean) / std

    _, singular_vals, _ = np.linalg.svd(Z, full_matrices=False)
    eigvals = (singular_vals**2) / (len(Z) - 1)
    ratios = eigvals / np.sum(eigvals)
    cum = np.cumsum(ratios)

    dim_var = int(np.searchsorted(cum, variance_threshold) + 1)
    dim_kaiser = int(np.sum(eigvals >= 1.0))

    return {
        "n_features": int(X.shape[1]),
        "variance_threshold": variance_threshold,
        "intrinsic_dim_variance": dim_var,
        "intrinsic_dim_kaiser": dim_kaiser,
        "explained_ratio": [round(float(v), 4) for v in ratios],
        "cumulative_ratio": [round(float(v), 4) for v in cum],
    }


def estimate_intrinsic_dim_mle(sensors: np.ndarray, k: int = 8) -> float:
    """Estimate intrinsic dimension via Levina-Bickel k-NN maximum likelihood."""
    X = np.asarray(sensors, dtype=float)
    diff = X[:, None, :] - X[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    dists.sort(axis=1)

    # Column 0 is self-distance 0; take 1..k nearest neighbors
    knn = np.maximum(dists[:, 1 : k + 1], 1e-9)
    rk = knn[:, -1][:, None]
    logs = np.log(rk / knn[:, :-1])
    inv_dims = np.mean(logs, axis=1)
    valid = inv_dims[inv_dims > 1e-9]
    return round(float(1.0 / np.mean(valid)), 2)


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    bins: int = 18,
) -> dict[str, Any]:
    """Compute nonparametric percentile bootstrap CI and histogram for sample mean."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)

    boot_means = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot_means[b] = float(np.mean(sample))

    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    counts, edges = np.histogram(boot_means, bins=bins)

    return {
        "sample_mean": round(float(np.mean(arr)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_resamples": n_resamples,
        "histogram": [
            {
                "bin_start": round(float(edges[i]), 3),
                "bin_end": round(float(edges[i + 1]), 3),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ],
    }
