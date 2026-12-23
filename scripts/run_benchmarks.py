"""Reproducible benchmark runner for KairoLab across distinct frequencies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forecasting_platform.contracts import ForecastConfig
from forecasting_platform.pipeline import run_kairolab_pipeline

ROOT = Path(__file__).resolve().parent.parent


def make_monthly_airline_fixture() -> pd.DataFrame:
    """Classic monthly airline-style multiplicative trend + seasonality fixture."""
    # 144 months (1949-01 to 1960-12)
    dates = pd.date_range("1949-01-01", periods=144, freq="MS")
    t = np.arange(144, dtype=float)
    trend = 112.0 + 2.6 * t
    season = (
        1.0
        + 0.18 * np.sin(2 * np.pi * t / 12.0 - 0.5)
        + 0.06 * np.cos(4 * np.pi * t / 12.0)
    )
    rng = np.random.default_rng(42)
    y = np.round(trend * season + rng.normal(0, 6.0, size=144), 1)
    return pd.DataFrame({"month": dates, "passengers": y})


def make_hourly_demand_fixture() -> pd.DataFrame:
    """Hourly electricity-style demand fixture with 24h and 168h cycles."""
    dates = pd.date_range("2025-01-01 00:00:00", periods=24 * 28, freq="h")
    t = np.arange(len(dates), dtype=float)
    daily = 40.0 * np.sin(2 * np.pi * (t - 6) / 24.0)
    weekly = 15.0 * np.sin(2 * np.pi * t / 168.0)
    rng = np.random.default_rng(7)
    y = np.round(250.0 + daily + weekly + rng.normal(0, 4.0, size=len(dates)), 2)
    return pd.DataFrame({"timestamp": dates, "load_mw": y})


def run_and_print(name: str, df: pd.DataFrame, config: ForecastConfig) -> None:
    res = run_kairolab_pipeline(df, config)
    print(f"\n=== {name} ===")
    print(
        f"rows={len(df)} | freq={res.frequency} | "
        f"confirmed_seasons={res.confirmed_seasonal_periods} | "
        f"selected={res.selected_model} | runtime={res.runtime_seconds:.3f}s"
    )
    print("Validation (fixed-origin):")
    for m in res.validation_scores:
        skill = (
            f"{m.baseline_skill_pct:+.1f}%"
            if m.baseline_skill_pct is not None
            else "n/a"
        )
        mase = f"{m.mase:.3f}" if m.mase is not None else "n/a"
        print(
            f"  {m.model_name:26s} RMSE={m.rmse:8.3f} MAE={m.mae:8.3f} "
            f"MASE={mase} skill={skill}"
        )
    print("Holdout (untouched):")
    for m in res.holdout_metrics:
        skill = (
            f"{m.baseline_skill_pct:+.1f}%"
            if m.baseline_skill_pct is not None
            else "n/a"
        )
        mase = f"{m.mase:.3f}" if m.mase is not None else "n/a"
        print(
            f"  {m.model_name:26s} RMSE={m.rmse:8.3f} MAE={m.mae:8.3f} "
            f"MASE={mase} skill={skill}"
        )


def main() -> None:
    sales_path = ROOT / "data" / "sample_sales.csv"
    sales_df = pd.read_csv(sales_path)
    run_and_print(
        "Bundled Daily Sales (sample_sales.csv)",
        sales_df,
        ForecastConfig(
            timestamp_column="date", target_column="sales", horizon=14, folds=3
        ),
    )
    run_and_print(
        "Monthly Airline-Style Fixture (144 months)",
        make_monthly_airline_fixture(),
        ForecastConfig(
            timestamp_column="month", target_column="passengers", horizon=12, folds=3
        ),
    )
    run_and_print(
        "Hourly Demand Fixture (672 hours)",
        make_hourly_demand_fixture(),
        ForecastConfig(
            timestamp_column="timestamp", target_column="load_mw", horizon=24, folds=3
        ),
    )


if __name__ == "__main__":
    main()
