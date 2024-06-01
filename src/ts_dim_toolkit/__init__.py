"""Time-series anomaly detection, AR(p) forecasting, and intrinsic dimensionality toolkit."""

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

__all__ = [
    "ar_forecast",
    "bootstrap_ci",
    "compute_ewma_chart",
    "estimate_intrinsic_dim_mle",
    "generate_process_stream",
    "pca_intrinsic_dim",
]
