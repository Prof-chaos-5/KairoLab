"""Regression and correctness tests for KairoLab P0 specification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting_platform.contracts import ForecastConfig
from forecasting_platform.data_loader import load_data
from forecasting_platform.evaluation import build_fixed_origin_folds, compute_metrics
from forecasting_platform.features import (
    build_feature_spec,
    build_next_step_features,
    create_features_with_spec,
)
from forecasting_platform.pipeline import (
    run_grouped_kairolab_pipeline,
    run_kairolab_pipeline,
)
from forecasting_platform.quality import (
    audit_raw_dataframe,
    find_problem_rows,
    ingest_and_clean,
)
from forecasting_platform.reporting import (
    dataframe_to_safe_csv,
    export_html_report,
    export_manifest_json,
)
from forecasting_platform.training.models import (
    DriftAdapter,
    NaiveAdapter,
    SeasonalNaiveAdapter,
)


def make_daily_series(periods: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=periods, freq="D"),
            "value": [
                100.0 + 0.4 * i + 5.0 * np.sin(2 * np.pi * i / 7.0) + rng.normal(0, 1.0)
                for i in range(periods)
            ],
        }
    )


def make_monthly_series(periods: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "month": pd.date_range("2020-01-01", periods=periods, freq="MS"),
            "passengers": [
                200.0
                + 2.0 * i
                + 25.0 * np.sin(2 * np.pi * i / 12.0)
                + rng.normal(0, 2.0)
                for i in range(periods)
            ],
        }
    )


def make_hourly_series(periods: int = 240, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ts": pd.date_range("2025-06-01 00:00:00", periods=periods, freq="h"),
            "load": [
                50.0 + 10.0 * np.sin(2 * np.pi * i / 24.0) + rng.normal(0, 0.5)
                for i in range(periods)
            ],
        }
    )


def test_future_target_mutation_invariance() -> None:
    """Mutating future holdout actuals must NOT change holdout predictions."""
    df = make_daily_series(periods=120)
    horizon = 10
    config = ForecastConfig(
        timestamp_column="timestamp",
        target_column="value",
        horizon=horizon,
        holdout_size=horizon,
        folds=3,
        seed=42,
    )

    res_orig = run_kairolab_pipeline(df, config)

    mutated = df.copy()
    mutated.loc[mutated.index[-horizon:], "value"] = 999999.0
    res_mut = run_kairolab_pipeline(mutated, config)

    assert res_orig.selected_model == res_mut.selected_model
    np.testing.assert_allclose(
        res_orig.holdout_predictions["prediction"].to_numpy(),
        res_mut.holdout_predictions["prediction"].to_numpy(),
        atol=1e-12,
    )
    # Evaluation metrics MUST reflect the mutated actuals
    orig_rmse = next(
        m.rmse
        for m in res_orig.holdout_metrics
        if m.model_name == res_orig.selected_model
    )
    mut_rmse = next(
        m.rmse
        for m in res_mut.holdout_metrics
        if m.model_name == res_mut.selected_model
    )
    assert mut_rmse > orig_rmse


def test_split_chronology_no_overlap() -> None:
    """Validation folds must be strictly chronological and non-overlapping."""
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=90, freq="D"),
            "y": np.arange(90, dtype=float),
            "observed": True,
        }
    )
    folds, warnings = build_fixed_origin_folds(
        df, horizon=10, requested_folds=3, min_train_rows=12
    )
    assert not warnings
    assert len(folds) == 3

    seen_val_dates: set[pd.Timestamp] = set()
    for fold in folds:
        assert fold.train_df["ds"].max() < fold.val_df["ds"].min()
        assert len(fold.val_df) == 10
        fold_dates = set(fold.val_df["ds"])
        assert seen_val_dates.isdisjoint(fold_dates)
        seen_val_dates.update(fold_dates)


def test_rolling_feature_causality() -> None:
    """Target at t must never enter its own lag or rolling features."""
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=25, freq="D"),
            "y": np.arange(1.0, 26.0),
        }
    )
    spec = build_feature_spec("D", seasonal_periods=(7,), train_length=25)
    feat_df = create_features_with_spec(df, "y", "ds", spec)

    # Row index 20 (y=21): lag_1 must be 20, rolling_mean_7 must be mean(14..20)=17.0
    assert feat_df.loc[20, "y_lag_1"] == 20.0
    assert feat_df.loc[20, "y_rolling_mean_7"] == pytest.approx(17.0)

    # Single-step builder must match create_features_with_spec identically
    next_row = build_next_step_features(
        history_values=df["y"].iloc[:20].tolist(),
        next_timestamp=pd.Timestamp(df["ds"].iloc[20]),
        target_column="y",
        spec=spec,
    )
    assert next_row["y_lag_1"].iloc[0] == feat_df.loc[20, "y_lag_1"]
    assert next_row["y_rolling_mean_7"].iloc[0] == pytest.approx(
        feat_df.loc[20, "y_rolling_mean_7"]
    )


def test_baseline_hand_calculated_correctness() -> None:
    """Naive, seasonal naive, and drift must match hand-calculated outputs."""
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=6, freq="D"),
            "y": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        }
    )
    spec = build_feature_spec(
        "D", seasonal_periods=(), train_length=6, min_train_after_warmup=1
    )
    future_ts = pd.date_range("2025-01-07", periods=3, freq="D")

    naive = NaiveAdapter()
    naive.fit(history, spec, seasonal_period=None)
    np.testing.assert_allclose(naive.forecast(3, future_ts, spec), [20.0, 20.0, 20.0])

    snaive = SeasonalNaiveAdapter()
    snaive.fit(history, spec, seasonal_period=3)
    np.testing.assert_allclose(snaive.forecast(3, future_ts, spec), [16.0, 18.0, 20.0])

    drift = DriftAdapter()
    drift.fit(history, spec, seasonal_period=None)
    # slope = (20 - 10) / 5 = 2.0
    np.testing.assert_allclose(drift.forecast(3, future_ts, spec), [22.0, 24.0, 26.0])


def test_monthly_and_hourly_calendar_preservation() -> None:
    """Monthly MS and hourly h frequencies must be preserved in future timestamps."""
    monthly_cfg = ForecastConfig(
        timestamp_column="month",
        target_column="passengers",
        horizon=6,
        holdout_size=6,
        folds=2,
    )
    monthly_res = run_kairolab_pipeline(make_monthly_series(60), monthly_cfg)
    assert monthly_res.frequency == "MS"
    assert pd.Timestamp(monthly_res.future_predictions["ds"].iloc[0]) == pd.Timestamp(
        "2025-01-01"
    )
    assert pd.Timestamp(monthly_res.future_predictions["ds"].iloc[1]) == pd.Timestamp(
        "2025-02-01"
    )

    hourly_cfg = ForecastConfig(
        timestamp_column="ts",
        target_column="load",
        horizon=12,
        holdout_size=12,
        folds=3,
    )
    hourly_res = run_kairolab_pipeline(make_hourly_series(240), hourly_cfg)
    assert hourly_res.frequency in ("h", "H")
    diffs = hourly_res.future_predictions["ds"].diff().dropna()
    assert (diffs == pd.Timedelta(hours=1)).all()


def test_duplicates_and_missing_periods_policies() -> None:
    """Reject by default, and explicitly clean when policy is configured."""
    df = make_daily_series(periods=60)
    # Inject duplicate and gap
    dup_df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        ingest_and_clean(
            dup_df,
            ForecastConfig(
                timestamp_column="timestamp",
                target_column="value",
                duplicate_policy="reject",
            ),
        )

    cleaned_dup = ingest_and_clean(
        dup_df,
        ForecastConfig(
            timestamp_column="timestamp", target_column="value", duplicate_policy="mean"
        ),
    )
    assert cleaned_dup.audit_after.cleaned_rows == 60
    assert any("duplicate" in msg.lower() for msg in cleaned_dup.cleaning_log)

    gap_df = df.drop(index=[10, 11]).reset_index(drop=True)
    with pytest.raises(ValueError, match="missing period"):
        ingest_and_clean(
            gap_df,
            ForecastConfig(
                timestamp_column="timestamp",
                target_column="value",
                missing_policy="reject",
            ),
        )

    filled = ingest_and_clean(
        gap_df,
        ForecastConfig(
            timestamp_column="timestamp",
            target_column="value",
            missing_policy="ffill",
            max_fill_gap=3,
        ),
    )
    assert filled.audit_after.imputed_periods == 2
    assert filled.canonical_df["observed"].sum() == 58


def test_constant_zero_target_no_division_by_zero() -> None:
    """Zero/constant targets must yield None for undefined MAPE/MASE/skill."""
    summary = compute_metrics(
        model_name="naive",
        y_true=np.zeros(10),
        y_pred=np.zeros(10),
        mase_denominators=[None],
        baseline_rmse=0.0,
    )
    assert summary.rmse == 0.0
    assert summary.mae == 0.0
    assert summary.mape is None
    assert summary.mape_coverage == 0
    assert summary.mase is None
    assert summary.baseline_skill_pct is None


def test_determinism_same_seed() -> None:
    """Identical inputs and seed must produce identical forecasts."""
    df = make_daily_series(periods=100)
    cfg = ForecastConfig(
        timestamp_column="timestamp",
        target_column="value",
        horizon=7,
        holdout_size=7,
        folds=3,
        seed=123,
    )
    res1 = run_kairolab_pipeline(df, cfg)
    res2 = run_kairolab_pipeline(df, cfg)
    assert res1.selected_model == res2.selected_model
    np.testing.assert_allclose(
        res1.future_predictions["prediction"].to_numpy(),
        res2.future_predictions["prediction"].to_numpy(),
    )


def test_csv_formula_escaping_and_manifest() -> None:
    """Formula-like strings must be escaped in CSV exports and manifest must serialize."""
    unsafe_df = pd.DataFrame(
        {"note": ["=CMD()", "+1+1", "normal"], "val": [1.0, 2.0, 3.0]}
    )
    csv_text = dataframe_to_safe_csv(unsafe_df)
    assert "'=CMD()" in csv_text
    assert "'+1+1" in csv_text

    res = run_kairolab_pipeline(
        make_daily_series(periods=90),
        ForecastConfig(timestamp_column="timestamp", target_column="value", horizon=7),
    )
    manifest_json = export_manifest_json(res)
    assert res.run_id in manifest_json
    assert res.selected_model in manifest_json


def test_ambiguous_dates_and_infinite_values_rejected() -> None:
    """Ambiguous slash dates without format and infinite targets must fail audit."""
    ambig = pd.DataFrame(
        {"ds": ["13/01/2025", "01/14/2025", "02/01/2025"], "y": [1.0, 2.0, 3.0]}
    )
    audit, _, _ = audit_raw_dataframe(
        ambig, ForecastConfig(timestamp_column="ds", target_column="y")
    )
    assert not audit.passed
    assert any(i.code == "AMBIGUOUS_DATE_FORMAT" for i in audit.issues)

    inf_df = make_daily_series(periods=30)
    inf_df.loc[3, "value"] = np.inf
    audit_inf, _, _ = audit_raw_dataframe(
        inf_df, ForecastConfig(timestamp_column="timestamp", target_column="value")
    )
    assert not audit_inf.passed
    assert any(i.code == "INFINITE_TARGETS" for i in audit_inf.issues)


def test_group_isolation_and_partial_failure() -> None:
    """Changing group B must not affect group A; short group B fails gracefully."""
    df_a = make_daily_series(periods=90, seed=1).assign(store="A")
    df_b = make_daily_series(periods=90, seed=2).assign(store="B")
    df_short = make_daily_series(periods=10, seed=3).assign(store="C_short")
    combined = pd.concat([df_a, df_b, df_short], ignore_index=True)

    cfg = ForecastConfig(
        timestamp_column="timestamp",
        target_column="value",
        group_columns=("store",),
        horizon=7,
        folds=3,
        seed=42,
    )
    res1 = run_grouped_kairolab_pipeline(combined, cfg)
    assert set(res1.group_results.keys()) == {"A", "B"}
    assert len(res1.failed_groups) == 1
    assert res1.failed_groups[0].series_id == "C_short"

    # Mutate group B wildly; group A must remain identical
    mutated = combined.copy()
    mutated.loc[mutated["store"] == "B", "value"] *= 100.0
    res2 = run_grouped_kairolab_pipeline(mutated, cfg)
    np.testing.assert_allclose(
        res1.group_results["A"].future_predictions["prediction"].to_numpy(),
        res2.group_results["A"].future_predictions["prediction"].to_numpy(),
    )


def test_empirical_interval_coverage_and_html_report(tmp_path) -> None:
    """Prediction intervals must calibrate on OOF residuals and export HTML/Excel."""
    df = make_daily_series(periods=120, seed=5)
    cfg = ForecastConfig(
        timestamp_column="timestamp",
        target_column="value",
        horizon=7,
        folds=3,
        interval_level=0.80,
    )
    res = run_kairolab_pipeline(df, cfg)
    assert res.interval_summary is not None
    assert res.interval_summary.calibration_samples == 21
    assert res.interval_summary.holdout_coverage is not None
    assert 0.0 <= res.interval_summary.holdout_coverage <= 1.0
    assert (res.future_predictions["upper"] >= res.future_predictions["lower"]).all()

    html_doc = export_html_report(res)
    assert "<!DOCTYPE html>" in html_doc
    assert res.selected_model in html_doc

    xlsx_path = tmp_path / "sample.xlsx"
    df.to_excel(xlsx_path, index=False)
    loaded = load_data(xlsx_path)
    assert len(loaded) == len(df)


def test_kairolab_api_endpoint() -> None:
    """FastAPI /kairolab/forecast must preserve timestamp precision and return metrics."""
    from fastapi.testclient import TestClient

    from forecasting_platform.api.main import app

    client = TestClient(app)
    df = make_hourly_series(periods=120, seed=9)
    resp = client.post(
        "/kairolab/forecast",
        json={
            "timestamps": [ts.isoformat() for ts in df["ts"]],
            "values": df["load"].tolist(),
            "timestamp_column": "ts",
            "target_column": "load",
            "horizon": 6,
            "folds": 2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["frequency"] in ("h", "H")
    assert len(body["future_predictions"]) == 6
    assert "T" in body["future_predictions"][0]["ds"]
    assert body["interval_summary"] is not None


def test_find_problem_rows_and_recommendations() -> None:
    """find_problem_rows must flag offending rows and emit actionable fixes."""
    df = pd.DataFrame(
        {
            "ds": ["2025-01-01", "2025-01-02", "2025-01-02", "not-a-date"],
            "y": [10.0, "bad", 12.0, np.inf],
        }
    )
    cfg = ForecastConfig(timestamp_column="ds", target_column="y")
    problem_df, recs = find_problem_rows(df, cfg)

    assert not problem_df.empty
    issue_types = set(problem_df["issue_type"])
    assert {
        "DUPLICATE_TIMESTAMP",
        "NON_NUMERIC_TARGET",
        "INVALID_TIMESTAMP",
        "INFINITE_TARGET",
    } <= issue_types
    assert any("Duplicate timestamps" in r for r in recs)
    assert any("Unparseable timestamps" in r for r in recs)
