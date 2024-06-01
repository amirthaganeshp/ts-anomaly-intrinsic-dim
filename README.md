# Time-Series Anomaly & Intrinsic Dimensionality Toolkit

Statistical process monitoring, autoregressive forecasting, PCA/MLE intrinsic dimensionality estimation, and nonparametric bootstrap inference inspired by Georgia Tech **ISYE 6405** & **ISYE 6404**.

**Live Interactive Explorer:** https://amirthaganeshp.github.io/ts-anomaly-intrinsic-dim/

## Modules
- **`timeseries.py`:** Seeded multi-sensor stream generator with injected shifts, **EWMA Control Chart** (`UCL`/`LCL` time-varying limits), and **AR(p)** rolling forecast evaluator.
- **`dimensionality.py`:** Standardized **PCA scree/cumulative variance**, **Levina-Bickel k-NN MLE intrinsic dimension**, and **nonparametric percentile bootstrap** CIs.
- **`docs/`:** Interactive browser EWMA control-chart explorer (live `λ` and `L`-sigma sliders), PCA intrinsic dimension scree plot, and bootstrap distribution histogram.

## Quickstart

```bash
uv sync
uv run ruff check .
uv run pytest -v
uv run ts-dim analyze --seed 42
```
