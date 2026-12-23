"""Fixed-origin expanding-window backtesting, holdout evaluation, and metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting_platform.contracts import MetricSummary, SkippedModel
from forecasting_platform.features import FeatureSpec, build_feature_spec
from forecasting_platform.frequency import (
    candidate_seasonal_periods,
    confirm_seasonal_periods,
)
from forecasting_platform.training.models import ForecastAdapter


@dataclass(frozen=True)
class FixedOriginFold:
    """One expanding-window fixed-origin validation fold."""

    fold_index: int
    origin_timestamp: pd.Timestamp
    train_df: pd.DataFrame
    val_df: pd.DataFrame


def build_fixed_origin_folds(
    pre_holdout_df: pd.DataFrame,
    horizon: int,
    requested_folds: int = 3,
    min_train_rows: int = 12,
) -> tuple[list[FixedOriginFold], list[str]]:
    """Construct non-overlapping horizon-sized expanding-window folds.

    Returns ``(folds, warnings)``. If fewer than ``requested_folds`` fit while
    preserving ``min_train_rows``, reduces the fold count and emits a warning.
    """
    n = len(pre_holdout_df)
    warnings: list[str] = []

    max_possible_folds = (n - min_train_rows) // horizon
    if max_possible_folds < 1:
        raise ValueError(
            f"Insufficient pre-holdout history ({n} rows) for horizon={horizon} "
            f"and min_train_rows={min_train_rows}."
        )

    actual_folds = min(requested_folds, max_possible_folds)
    if actual_folds < requested_folds:
        warnings.append(
            f"Requested {requested_folds} validation folds, but history only supports "
            f"{actual_folds} complete horizon-{horizon} fold(s)."
        )

    folds: list[FixedOriginFold] = []
    # Place folds at the end of pre_holdout_df, non-overlapping
    first_val_start = n - actual_folds * horizon
    for idx in range(actual_folds):
        val_start = first_val_start + idx * horizon
        val_end = val_start + horizon
        train_df = pre_holdout_df.iloc[:val_start].reset_index(drop=True)
        val_df = pre_holdout_df.iloc[val_start:val_end].reset_index(drop=True)
        folds.append(
            FixedOriginFold(
                fold_index=idx + 1,
                origin_timestamp=pd.Timestamp(train_df["ds"].iloc[-1]),
                train_df=train_df,
                val_df=val_df,
            )
        )

    return folds, warnings


def compute_mase_denominator(
    y_train: np.ndarray,
    seasonal_period: int | None = None,
) -> float | None:
    """Compute training-only in-sample naive/seasonal-naive MAE denominator."""
    step = (
        seasonal_period
        if (seasonal_period and seasonal_period > 1 and len(y_train) > seasonal_period)
        else 1
    )
    if len(y_train) <= step:
        return None
    diffs = np.abs(y_train[step:] - y_train[:-step])
    denom = float(np.mean(diffs))
    return denom if denom > 0.0 else None


def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    observed_mask: np.ndarray | None = None,
    mase_denominators: list[float | None] | None = None,
    baseline_rmse: float | None = None,
    n_folds: int = 1,
    horizon_steps: np.ndarray | None = None,
) -> MetricSummary:
    """Compute RMSE, MAE, safe MAPE, MASE, baseline skill, and per-horizon RMSE."""
    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        yt = np.asarray(y_true, dtype=float)[mask]
        yp = np.asarray(y_pred, dtype=float)[mask]
        hs = np.asarray(horizon_steps)[mask] if horizon_steps is not None else None
    else:
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        hs = horizon_steps

    if len(yt) == 0:
        raise ValueError("No observed target values available for scoring.")

    errors = yt - yp
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))

    nonzero_mask = yt != 0.0
    mape_coverage = int(np.sum(nonzero_mask))
    if mape_coverage > 0:
        mape = float(np.mean(np.abs(errors[nonzero_mask] / yt[nonzero_mask])) * 100.0)
    else:
        mape = None

    mase: float | None = None
    if mase_denominators:
        valid_denoms = [d for d in mase_denominators if d is not None and d > 0.0]
        if valid_denoms:
            mean_denom = float(np.mean(valid_denoms))
            if mean_denom > 0.0:
                mase = float(mae / mean_denom)

    baseline_skill_pct: float | None = None
    if baseline_rmse is not None and baseline_rmse > 0.0:
        baseline_skill_pct = float(100.0 * (1.0 - rmse / baseline_rmse))

    per_horizon_rmse: tuple[float, ...] = ()
    if hs is not None and len(hs) > 0:
        unique_steps = sorted(np.unique(hs).tolist())
        per_horizon_rmse = tuple(
            float(np.sqrt(np.mean((errors[hs == step]) ** 2))) for step in unique_steps
        )

    return MetricSummary(
        model_name=model_name,
        rmse=rmse,
        mae=mae,
        mape=mape,
        mape_coverage=mape_coverage,
        mase=mase,
        baseline_skill_pct=baseline_skill_pct,
        n_observations=int(len(yt)),
        n_folds=n_folds,
        per_horizon_rmse=per_horizon_rmse,
    )


def evaluate_fixed_origin_backtest(
    candidates: list[ForecastAdapter],
    folds: list[FixedOriginFold],
    freq: str,
    seasonal_period_override: int | None = None,
    seed: int = 42,
    nonnegative_target: bool = False,
) -> tuple[
    list[MetricSummary],
    list[SkippedModel],
    dict[str, int],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    """Run fixed-origin multi-step backtesting across all folds.

    Every candidate is fit on fold-local training history ONLY and forecasts
    the entire validation horizon without seeing actual intermediate targets.
    """
    complexity_ranks = {c.model_id: c.complexity_rank for c in candidates}

    # Pre-compute fold-local seasonality & FeatureSpec so all models see identical
    # fold setups
    fold_configs: list[
        tuple[FixedOriginFold, int | None, FeatureSpec, float | None]
    ] = []
    cand_periods = candidate_seasonal_periods(freq)

    for fold in folds:
        confirmed = confirm_seasonal_periods(
            fold.train_df["y"],
            candidates=cand_periods,
            override=seasonal_period_override,
        )
        primary_season = confirmed[0] if confirmed else None
        spec = build_feature_spec(
            freq=freq,
            seasonal_periods=confirmed,
            train_length=len(fold.train_df),
        )
        denom = compute_mase_denominator(
            fold.train_df["y"].to_numpy(dtype=float),
            seasonal_period=primary_season,
        )
        fold_configs.append((fold, primary_season, spec, denom))

    raw_results: dict[str, dict[str, list[np.ndarray]]] = {}
    mase_denoms_by_model: dict[str, list[float | None]] = {}
    skipped: list[SkippedModel] = []

    for adapter_template in candidates:
        model_id = adapter_template.model_id
        y_trues: list[np.ndarray] = []
        y_preds: list[np.ndarray] = []
        obs_masks: list[np.ndarray] = []
        h_steps: list[np.ndarray] = []
        denoms: list[float | None] = []
        failed_reason: str | None = None

        for fold, primary_season, spec, denom in fold_configs:
            eligible, reason = adapter_template.check_eligibility(
                history_len=len(fold.train_df),
                seasonal_period=primary_season,
                feature_spec=spec,
            )
            if not eligible:
                failed_reason = reason or "Ineligible on validation fold."
                break

            try:
                model = adapter_template.clone()
                model.fit(
                    history=fold.train_df,
                    feature_spec=spec,
                    seasonal_period=primary_season,
                    seed=seed,
                )
                future_ts = pd.DatetimeIndex(fold.val_df["ds"])
                preds = model.forecast(
                    horizon=len(fold.val_df),
                    future_timestamps=future_ts,
                    feature_spec=spec,
                    nonnegative=nonnegative_target,
                )
                if not np.all(np.isfinite(preds)):
                    raise ValueError("Model produced non-finite predictions.")
            except Exception as exc:
                failed_reason = f"Failed on fold {fold.fold_index}: {exc}"
                break

            y_trues.append(fold.val_df["y"].to_numpy(dtype=float))
            y_preds.append(preds)
            obs_masks.append(fold.val_df["observed"].to_numpy(dtype=bool))
            h_steps.append(np.arange(1, len(fold.val_df) + 1))
            denoms.append(denom)

        if failed_reason is not None:
            skipped.append(SkippedModel(model_name=model_id, reason=failed_reason))
        else:
            raw_results[model_id] = {
                "y_true": y_trues,
                "y_pred": y_preds,
                "obs": obs_masks,
                "steps": h_steps,
            }
            mase_denoms_by_model[model_id] = denoms

    if not raw_results:
        raise ValueError(
            "All candidate models were skipped or failed during backtesting: "
            + "; ".join(f"{s.model_name}: {s.reason}" for s in skipped)
        )

    # Compute naive baseline RMSE first if available for skill calculation
    naive_rmse: float | None = None
    if "naive" in raw_results:
        naive_summary = compute_metrics(
            model_name="naive",
            y_true=np.concatenate(raw_results["naive"]["y_true"]),
            y_pred=np.concatenate(raw_results["naive"]["y_pred"]),
            observed_mask=np.concatenate(raw_results["naive"]["obs"]),
        )
        naive_rmse = naive_summary.rmse

    summaries: list[MetricSummary] = []
    for model_id, arrays in raw_results.items():
        summaries.append(
            compute_metrics(
                model_name=model_id,
                y_true=np.concatenate(arrays["y_true"]),
                y_pred=np.concatenate(arrays["y_pred"]),
                observed_mask=np.concatenate(arrays["obs"]),
                mase_denominators=mase_denoms_by_model[model_id],
                baseline_rmse=naive_rmse,
                n_folds=len(folds),
                horizon_steps=np.concatenate(arrays["steps"]),
            )
        )

    # Deterministic sort: lowest RMSE, tie-break by simpler model
    summaries.sort(
        key=lambda m: (m.rmse, complexity_ranks.get(m.model_name, 999), m.model_name)
    )

    residuals_by_model: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for model_id, arrays in raw_results.items():
        yt = np.concatenate(arrays["y_true"])
        yp = np.concatenate(arrays["y_pred"])
        obs = np.concatenate(arrays["obs"])
        steps = np.concatenate(arrays["steps"])
        residuals_by_model[model_id] = (yt - yp, obs, steps)

    return summaries, skipped, complexity_ranks, residuals_by_model


def calibrate_interval_radii(
    residuals: np.ndarray,
    observed_mask: np.ndarray,
    horizon_steps: np.ndarray,
    horizon: int,
    level: float,
) -> tuple[np.ndarray, int]:
    """Calibrate horizon-specific empirical conformal interval radii.

    Uses observed out-of-fold validation residuals only (never holdout).
    Falls back to pooled absolute residuals when a step has < 2 samples.
    """
    mask = np.asarray(observed_mask, dtype=bool)
    abs_err = np.abs(np.asarray(residuals, dtype=float)[mask])
    steps = np.asarray(horizon_steps)[mask]

    n_total = len(abs_err)
    if n_total < 2 or not (0.0 < level < 1.0):
        return np.array([], dtype=float), 0

    pooled_q = float(np.quantile(abs_err, min(1.0, level * (n_total + 1) / n_total)))
    radii = np.empty(horizon, dtype=float)
    for h in range(1, horizon + 1):
        step_err = abs_err[steps == h]
        if len(step_err) >= 2:
            n_h = len(step_err)
            q = min(1.0, level * (n_h + 1) / n_h)
            radii[h - 1] = float(np.quantile(step_err, q))
        else:
            radii[h - 1] = pooled_q
    return radii, n_total


def apply_prediction_intervals(
    predictions: np.ndarray,
    radii: np.ndarray,
    nonnegative: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) bounds for ``predictions`` given ``radii``."""
    step_radii = radii[: len(predictions)]
    lower = predictions - step_radii
    upper = predictions + step_radii
    if nonnegative:
        lower = np.maximum(lower, 0.0)
        upper = np.maximum(upper, 0.0)
    return lower, upper
