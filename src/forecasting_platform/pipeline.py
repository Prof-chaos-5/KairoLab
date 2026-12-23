"""End-to-end KairoLab forecasting orchestration and legacy pipeline wrapper."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting_platform.contracts import (
    ForecastConfig,
    GroupedRunResult,
    GroupFailure,
    IntervalSummary,
    MetricSummary,
    RunResult,
    SkippedModel,
)
from forecasting_platform.evaluation import (
    apply_prediction_intervals,
    build_fixed_origin_folds,
    calibrate_interval_radii,
    compute_mase_denominator,
    compute_metrics,
    evaluate_fixed_origin_backtest,
)
from forecasting_platform.features import (
    FEATURE_WARMUP_ROWS,
    build_feature_spec,
    create_features,
)
from forecasting_platform.forecasting import recursive_forecast
from forecasting_platform.frequency import (
    candidate_seasonal_periods,
    confirm_seasonal_periods,
    future_date_range,
    infer_step,
)
from forecasting_platform.preprocessing import prepare_series
from forecasting_platform.quality import compute_dataset_fingerprint, ingest_and_clean
from forecasting_platform.training import prepare_training_data
from forecasting_platform.training.backtest import (
    backtest_forecaster,
    make_backtest_splits,
)
from forecasting_platform.training.benchmark import (
    ModelEvaluation,
    evaluate_predictions,
    select_best_model,
)
from forecasting_platform.training.models import (
    Forecaster,
    build_default_forecasters,
    build_model_registry,
)
from forecasting_platform.training.splitter import split_time_series
from forecasting_platform.validation import ValidationReport, validate_dataframe

MIN_TRAINING_ROWS = 30
MIN_FOLD_TRAIN_ROWS = 12


def run_kairolab_pipeline(
    df: pd.DataFrame,
    config: ForecastConfig,
) -> RunResult:
    """Run the leak-free, fixed-origin KairoLab forecasting pipeline."""
    start_time = time.perf_counter()

    if config.horizon <= 0:
        raise ValueError("horizon must be greater than zero.")
    if config.folds <= 0:
        raise ValueError("folds must be greater than zero.")

    holdout_size = (
        config.holdout_size if config.holdout_size is not None else config.horizon
    )
    if holdout_size <= 0:
        raise ValueError("holdout_size must be greater than zero.")

    min_total_rows = holdout_size + config.horizon + MIN_FOLD_TRAIN_ROWS
    prepared = ingest_and_clean(df, config=config, min_rows=min_total_rows)
    canonical = prepared.canonical_df
    freq = prepared.frequency
    warnings: list[str] = []

    if len(canonical) < holdout_size + config.horizon + MIN_FOLD_TRAIN_ROWS:
        raise ValueError(
            f"Insufficient history ({len(canonical)} rows) for "
            f"holdout_size={holdout_size} and horizon={config.horizon}."
        )

    # 1. Reserve final chronological holdout before any tuning or seasonality check
    pre_holdout = canonical.iloc[:-holdout_size].reset_index(drop=True)
    holdout_df = canonical.iloc[-holdout_size:].reset_index(drop=True)

    # 2. Construct expanding-window fixed-origin folds on pre_holdout ONLY
    folds, fold_warnings = build_fixed_origin_folds(
        pre_holdout_df=pre_holdout,
        horizon=config.horizon,
        requested_folds=config.folds,
        min_train_rows=MIN_FOLD_TRAIN_ROWS,
    )
    warnings.extend(fold_warnings)

    # 3. Fixed-origin multi-step backtesting of eligible candidates
    candidates = build_model_registry(config.candidate_models)
    if not candidates:
        raise ValueError("No candidate models selected.")

    (
        val_scores,
        skipped_models,
        complexity_ranks,
        residuals_by_model,
    ) = evaluate_fixed_origin_backtest(
        candidates=candidates,
        folds=folds,
        freq=freq,
        seasonal_period_override=config.seasonal_period_override,
        seed=config.seed,
        nonnegative_target=config.nonnegative_target,
    )

    selected_model_id = val_scores[0].model_name

    # 4. Evaluate frozen candidates on untouched holdout (fit on pre_holdout ONLY)
    cand_periods = candidate_seasonal_periods(freq)
    pre_confirmed = confirm_seasonal_periods(
        pre_holdout["y"],
        candidates=cand_periods,
        override=config.seasonal_period_override,
    )
    pre_primary_season = pre_confirmed[0] if pre_confirmed else None
    pre_spec = build_feature_spec(
        freq=freq,
        seasonal_periods=pre_confirmed,
        train_length=len(pre_holdout),
    )
    holdout_mase_denom = compute_mase_denominator(
        pre_holdout["y"].to_numpy(dtype=float),
        seasonal_period=pre_primary_season,
    )
    holdout_timestamps = pd.DatetimeIndex(holdout_df["ds"])
    holdout_origin = pd.Timestamp(pre_holdout["ds"].iloc[-1])

    eligible_ids = {s.model_name for s in val_scores}
    holdout_preds_by_model: dict[str, np.ndarray] = {}
    holdout_failed: list[SkippedModel] = list(skipped_models)

    for template in candidates:
        if template.model_id not in eligible_ids:
            continue
        ok, reason = template.check_eligibility(
            history_len=len(pre_holdout),
            seasonal_period=pre_primary_season,
            feature_spec=pre_spec,
        )
        if not ok:
            holdout_failed.append(
                SkippedModel(
                    model_name=template.model_id,
                    reason=reason or "Ineligible on holdout.",
                )
            )
            continue
        try:
            model = template.clone()
            model.fit(
                history=pre_holdout,
                feature_spec=pre_spec,
                seasonal_period=pre_primary_season,
                seed=config.seed,
            )
            preds = model.forecast(
                horizon=holdout_size,
                future_timestamps=holdout_timestamps,
                feature_spec=pre_spec,
                nonnegative=config.nonnegative_target,
            )
            holdout_preds_by_model[template.model_id] = preds
        except Exception as exc:
            holdout_failed.append(
                SkippedModel(
                    model_name=template.model_id, reason=f"Holdout failed: {exc}"
                )
            )

    if selected_model_id not in holdout_preds_by_model:
        raise RuntimeError(
            f"Selected model '{selected_model_id}' failed during holdout evaluation."
        )

    naive_holdout_rmse: float | None = None
    if "naive" in holdout_preds_by_model:
        naive_holdout_rmse = compute_metrics(
            model_name="naive",
            y_true=holdout_df["y"].to_numpy(dtype=float),
            y_pred=holdout_preds_by_model["naive"],
            observed_mask=holdout_df["observed"].to_numpy(dtype=bool),
        ).rmse

    holdout_metrics: list[MetricSummary] = []
    h_steps = np.arange(1, holdout_size + 1)
    for model_id, preds in holdout_preds_by_model.items():
        holdout_metrics.append(
            compute_metrics(
                model_name=model_id,
                y_true=holdout_df["y"].to_numpy(dtype=float),
                y_pred=preds,
                observed_mask=holdout_df["observed"].to_numpy(dtype=bool),
                mase_denominators=[holdout_mase_denom],
                baseline_rmse=naive_holdout_rmse,
                n_folds=1,
                horizon_steps=h_steps,
            )
        )
    holdout_metrics.sort(
        key=lambda m: (m.rmse, complexity_ranks.get(m.model_name, 999), m.model_name)
    )

    holdout_predictions_df = pd.DataFrame(
        {
            "origin": holdout_origin,
            "ds": holdout_df["ds"],
            "horizon_step": h_steps,
            "actual": holdout_df["y"].to_numpy(dtype=float),
            "observed": holdout_df["observed"].to_numpy(dtype=bool),
            "prediction": holdout_preds_by_model[selected_model_id],
            "model_id": selected_model_id,
        }
    )

    # 5. Refit selected model on all available history and forecast future horizon
    full_confirmed = confirm_seasonal_periods(
        canonical["y"],
        candidates=cand_periods,
        override=config.seasonal_period_override,
    )
    full_primary_season = full_confirmed[0] if full_confirmed else None
    full_spec = build_feature_spec(
        freq=freq,
        seasonal_periods=full_confirmed,
        train_length=len(canonical),
    )

    selected_template = next(c for c in candidates if c.model_id == selected_model_id)
    final_model = selected_template.clone()
    final_model.fit(
        history=canonical,
        feature_spec=full_spec,
        seasonal_period=full_primary_season,
        seed=config.seed,
    )

    last_ts = pd.Timestamp(canonical["ds"].iloc[-1])
    future_ts = future_date_range(last_ts, horizon=config.horizon, step=freq)
    future_preds = final_model.forecast(
        horizon=config.horizon,
        future_timestamps=future_ts,
        feature_spec=full_spec,
        nonnegative=config.nonnegative_target,
    )

    future_predictions_df = pd.DataFrame(
        {
            "origin": last_ts,
            "ds": future_ts,
            "horizon_step": np.arange(1, config.horizon + 1),
            "prediction": future_preds,
            "model_id": selected_model_id,
        }
    )

    interval_summary: IntervalSummary | None = None
    if config.interval_level is not None and selected_model_id in residuals_by_model:
        res_err, res_obs, res_steps = residuals_by_model[selected_model_id]
        radii, cal_n = calibrate_interval_radii(
            residuals=res_err,
            observed_mask=res_obs,
            horizon_steps=res_steps,
            horizon=max(config.horizon, holdout_size),
            level=config.interval_level,
        )
        if len(radii) >= max(config.horizon, holdout_size):
            h_low, h_high = apply_prediction_intervals(
                holdout_predictions_df["prediction"].to_numpy(dtype=float),
                radii[:holdout_size],
                nonnegative=config.nonnegative_target,
            )
            holdout_predictions_df["lower"] = h_low
            holdout_predictions_df["upper"] = h_high

            f_low, f_high = apply_prediction_intervals(
                future_predictions_df["prediction"].to_numpy(dtype=float),
                radii[: config.horizon],
                nonnegative=config.nonnegative_target,
            )
            future_predictions_df["lower"] = f_low
            future_predictions_df["upper"] = f_high

            obs_mask = holdout_predictions_df["observed"].to_numpy(dtype=bool)
            if obs_mask.any():
                actual_obs = holdout_predictions_df["actual"].to_numpy(dtype=float)[
                    obs_mask
                ]
                low_obs = h_low[obs_mask]
                high_obs = h_high[obs_mask]
                coverage = float(
                    np.mean((actual_obs >= low_obs) & (actual_obs <= high_obs))
                )
                mean_width = float(np.mean(high_obs - low_obs))
            else:
                coverage = None
                mean_width = None

            interval_summary = IntervalSummary(
                level=config.interval_level,
                calibration_samples=cal_n,
                holdout_coverage=coverage,
                mean_width=mean_width,
            )

    interval_summary: IntervalSummary | None = None
    if config.interval_level is not None and selected_model_id in residuals_by_model:
        res_err, res_obs, res_steps = residuals_by_model[selected_model_id]
        radii, cal_n = calibrate_interval_radii(
            residuals=res_err,
            observed_mask=res_obs,
            horizon_steps=res_steps,
            horizon=max(config.horizon, holdout_size),
            level=config.interval_level,
        )
        if len(radii) >= max(config.horizon, holdout_size):
            h_low, h_high = apply_prediction_intervals(
                holdout_predictions_df["prediction"].to_numpy(dtype=float),
                radii[:holdout_size],
                nonnegative=config.nonnegative_target,
            )
            holdout_predictions_df["lower"] = h_low
            holdout_predictions_df["upper"] = h_high

            f_low, f_high = apply_prediction_intervals(
                future_predictions_df["prediction"].to_numpy(dtype=float),
                radii[: config.horizon],
                nonnegative=config.nonnegative_target,
            )
            future_predictions_df["lower"] = f_low
            future_predictions_df["upper"] = f_high

            obs_mask = holdout_predictions_df["observed"].to_numpy(dtype=bool)
            if obs_mask.any():
                actual_obs = holdout_predictions_df["actual"].to_numpy(dtype=float)[
                    obs_mask
                ]
                low_obs = h_low[obs_mask]
                high_obs = h_high[obs_mask]
                coverage = float(
                    np.mean((actual_obs >= low_obs) & (actual_obs <= high_obs))
                )
                mean_width = float(np.mean(high_obs - low_obs))
            else:
                coverage = None
                mean_width = None

            interval_summary = IntervalSummary(
                level=config.interval_level,
                calibration_samples=cal_n,
                holdout_coverage=coverage,
                mean_width=mean_width,
            )

    runtime = round(time.perf_counter() - start_time, 4)

    return RunResult(
        run_id=uuid.uuid4().hex[:12],
        dataset_fingerprint=prepared.dataset_fingerprint,
        config=config,
        warnings=tuple(warnings),
        audit_before=prepared.audit_before,
        audit_after=prepared.audit_after,
        cleaning_log=prepared.cleaning_log,
        frequency=freq,
        seasonal_candidates=cand_periods,
        confirmed_seasonal_periods=full_confirmed,
        feature_metadata=full_spec.to_dict(),
        validation_scores=tuple(val_scores),
        selected_model=selected_model_id,
        skipped_models=tuple(holdout_failed),
        holdout_predictions=holdout_predictions_df,
        holdout_metrics=tuple(holdout_metrics),
        future_predictions=future_predictions_df,
        runtime_seconds=runtime,
        interval_summary=interval_summary,
    )


def run_grouped_kairolab_pipeline(
    df: pd.DataFrame,
    config: ForecastConfig,
) -> GroupedRunResult:
    """Run KairoLab independently per group without cross-group leakage."""
    start_time = time.perf_counter()
    if not config.group_columns:
        raise ValueError("group_columns must be specified for grouped forecasting.")

    for col in config.group_columns:
        if col not in df.columns:
            raise ValueError(f"Grouping column '{col}' was not found.")

    fingerprint = compute_dataset_fingerprint(df)
    grouped = df.groupby(list(config.group_columns), sort=True, dropna=False)
    n_groups = grouped.ngroups
    if n_groups > config.max_groups:
        raise ValueError(
            f"Found {n_groups} groups, exceeding max_groups={config.max_groups}."
        )

    group_results: dict[str, RunResult] = {}
    failed_groups: list[GroupFailure] = []
    summary_rows: list[dict[str, object]] = []

    single_cfg = ForecastConfig(
        timestamp_column=config.timestamp_column,
        target_column=config.target_column,
        group_columns=(),
        timestamp_format=config.timestamp_format,
        frequency_override=config.frequency_override,
        seasonal_period_override=config.seasonal_period_override,
        horizon=config.horizon,
        holdout_size=config.holdout_size,
        folds=config.folds,
        seed=config.seed,
        duplicate_policy=config.duplicate_policy,
        missing_policy=config.missing_policy,
        max_fill_gap=config.max_fill_gap,
        candidate_models=config.candidate_models,
        nonnegative_target=config.nonnegative_target,
        interval_level=config.interval_level,
    )

    for key, group_df in grouped:
        series_id = (
            " | ".join(str(k) for k in key) if isinstance(key, tuple) else str(key)
        )
        try:
            res = run_kairolab_pipeline(group_df.reset_index(drop=True), single_cfg)
            # Tag predictions with series_id
            res.holdout_predictions.insert(0, "series_id", series_id)
            res.future_predictions.insert(0, "series_id", series_id)
            group_results[series_id] = res

            val_best = res.validation_scores[0]
            hold_best = next(
                m for m in res.holdout_metrics if m.model_name == res.selected_model
            )
            summary_rows.append(
                {
                    "series_id": series_id,
                    "selected_model": res.selected_model,
                    "frequency": res.frequency,
                    "validation_rmse": val_best.rmse,
                    "holdout_rmse": hold_best.rmse,
                    "holdout_mae": hold_best.mae,
                    "holdout_mase": hold_best.mase,
                    "holdout_skill_pct": hold_best.baseline_skill_pct,
                    "holdout_mape": hold_best.mape,
                    "interval_coverage": (
                        res.interval_summary.holdout_coverage
                        if res.interval_summary
                        else None
                    ),
                }
            )
        except Exception as exc:
            failed_groups.append(GroupFailure(series_id=series_id, reason=str(exc)))

    if not group_results:
        raise ValueError(
            "All groups failed: "
            + "; ".join(f"{g.series_id}: {g.reason}" for g in failed_groups)
        )

    return GroupedRunResult(
        run_id=uuid.uuid4().hex[:12],
        dataset_fingerprint=fingerprint,
        config=config,
        group_results=group_results,
        failed_groups=tuple(failed_groups),
        summary_table=pd.DataFrame(summary_rows),
        runtime_seconds=round(time.perf_counter() - start_time, 4),
    )


# ---------------------------------------------------------------------------
# Legacy ForecastPipelineResult & run_forecast_pipeline preserved for API/tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastPipelineResult:
    """Outputs produced by the legacy forecasting pipeline."""

    validation_report: ValidationReport
    backtest: list[ModelEvaluation]
    holdout: list[ModelEvaluation]
    selected_model: str
    evaluation: ModelEvaluation
    predictions: pd.Series
    forecast: pd.DataFrame
    future_forecast: pd.DataFrame
    train_rows: int


def run_forecast_pipeline(
    df: pd.DataFrame,
    target_column: str,
    timestamp_column: str,
    test_size: int = 30,
    horizon: int = 14,
    forecasters: list[Forecaster] | None = None,
) -> ForecastPipelineResult:
    """Run the legacy forecasting pipeline (kept compatible for existing API/tests)."""
    if test_size <= 0:
        raise ValueError("test_size must be greater than zero.")

    if horizon <= 0:
        raise ValueError("horizon must be greater than zero.")

    validation_report = validate_dataframe(
        df,
        timestamp_column=timestamp_column,
        target_column=target_column,
        min_rows=FEATURE_WARMUP_ROWS + MIN_TRAINING_ROWS + test_size,
    )

    if not validation_report.passed:
        raise ValueError(" ".join(validation_report.issues))

    series = prepare_series(
        df,
        timestamp_column=timestamp_column,
        target_column=target_column,
    )

    feature_df = create_features(
        series,
        target_column=target_column,
        timestamp_column=timestamp_column,
    )

    feature_df = feature_df.dropna().reset_index(drop=True)

    X, y = prepare_training_data(
        feature_df,
        target_column=target_column,
        timestamp_column=timestamp_column,
    )

    split = split_time_series(
        X,
        y,
        test_size=test_size,
    )

    candidates = forecasters or build_default_forecasters(target_column)
    backtest_splits = make_backtest_splits(split.X_train, split.y_train)

    backtest = [
        backtest_forecaster(forecaster, backtest_splits) for forecaster in candidates
    ]
    selected_model = select_best_model(backtest).model_name
    selected = next(f for f in candidates if f.name == selected_model)

    holdout: list[ModelEvaluation] = []
    holdout_predictions: dict[str, pd.Series] = {}

    for forecaster in candidates:
        forecaster.fit(split.X_train, split.y_train)
        holdout_predictions[forecaster.name] = forecaster.predict(split.X_test)
        holdout.append(
            evaluate_predictions(
                forecaster.name,
                split.y_test,
                holdout_predictions[forecaster.name],
            )
        )

    predictions = holdout_predictions[selected_model]
    evaluation = next(e for e in holdout if e.model_name == selected_model)

    forecast = pd.DataFrame(
        {
            timestamp_column: feature_df.loc[
                split.X_test.index,
                timestamp_column,
            ].to_numpy(),
            "actual": split.y_test.to_numpy(),
            "prediction": predictions.to_numpy(),
        }
    )

    selected.fit(X, y)

    future_forecast = recursive_forecast(
        selected,
        history=series,
        target_column=target_column,
        timestamp_column=timestamp_column,
        feature_columns=list(X.columns),
        horizon=horizon,
        step=infer_step(series, timestamp_column),
    )

    return ForecastPipelineResult(
        validation_report=validation_report,
        backtest=backtest,
        holdout=holdout,
        selected_model=selected_model,
        evaluation=evaluation,
        predictions=predictions,
        forecast=forecast,
        future_forecast=future_forecast,
        train_rows=len(split.X_train),
    )
