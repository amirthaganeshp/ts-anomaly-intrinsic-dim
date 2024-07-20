"""CLI for EWMA anomaly detection, AR(p) forecasting, PCA dim, and dashboard export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ts-dim",
        description="EWMA anomaly monitoring, AR(p) forecasting, and intrinsic dimensionality.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    an_p = sub.add_parser("analyze", help="Print summary analysis.")
    an_p.add_argument("--seed", type=int, default=42)

    exp_p = sub.add_parser("export-dashboard", help="Export JSON payload for docs/ UI.")
    exp_p.add_argument("--out", type=Path, default=Path("docs/data/dashboard.json"))
    exp_p.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stream = generate_process_stream(seed=args.seed)
    ewma = compute_ewma_chart(stream["signal"])
    ar = ar_forecast(stream["signal"])
    pca = pca_intrinsic_dim(stream["sensors"])
    mle_dim = estimate_intrinsic_dim_mle(stream["sensors"])
    boot = bootstrap_ci(stream["signal"][:60])

    if args.command == "analyze":
        print(
            json.dumps(
                {
                    "ewma_anomalies_count": len(ewma["anomalies"]),
                    "ar_test_rmse": ar["test_rmse"],
                    "pca_dim_90pct": pca["intrinsic_dim_variance"],
                    "mle_intrinsic_dim": mle_dim,
                    "bootstrap_ci95": [boot["ci_low"], boot["ci_high"]],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "export-dashboard":
        payload = {
            "t": stream["t"],
            "signal": stream["signal"],
            "injected_anomalies": stream["injected_anomalies"],
            "ewma": ewma,
            "ar": ar,
            "pca": pca,
            "mle_intrinsic_dim": mle_dim,
            "bootstrap": boot,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote dashboard data to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
