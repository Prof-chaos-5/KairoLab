"""Causal, frequency-adaptive lag, rolling, and calendar feature engineering."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from forecasting_platform.frequency import normalize_frequency_family

LAGS: tuple[int, ...] = (1, 7)
ROLLING_WINDOWS: tuple[int, ...] = (7, 14)

# Rows lost at the start of the series before every default feature is defined.
FEATURE_WARMUP_ROWS = max(*LAGS, *ROLLING_WINDOWS)


@dataclass(frozen=True)
class FeatureSpec:
    """Deterministic feature specification derived from training history only."""

    frequency_family: str
    lags: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    calendar_features: tuple[str, ...]

    @property
    def warmup_rows(self) -> int:
        max_lag = max(self.lags) if self.lags else 0
        max_win = max(self.rolling_windows) if self.rolling_windows else 0
        return max(max_lag, max_win, 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "frequency_family": self.frequency_family,
            "lags": list(self.lags),
            "rolling_windows": list(self.rolling_windows),
            "calendar_features": list(self.calendar_features),
            "warmup_rows": self.warmup_rows,
        }


def lag_column_name(target_column: str, lag: int) -> str:
    """Return the name of the lag feature for a target column."""
    return f"{target_column}_lag_{lag}"


def build_feature_spec(
    freq: str | None,
    seasonal_periods: tuple[int, ...],
    train_length: int,
    min_train_after_warmup: int = 12,
) -> FeatureSpec:
    """Select eligible lags, rolling windows, and calendar features from training history."""
    family = normalize_frequency_family(freq)

    if family == "hourly":
        candidate_windows = (6, 24)
        calendar_cols = ("hour", "day_of_week", "month", "is_weekend")
    elif family == "monthly":
        candidate_windows = (3, 6)
        calendar_cols = ("month", "quarter", "year")
    elif family == "daily":
        candidate_windows = (7, 14)
        calendar_cols = (
            "day_of_week",
            "day_of_month",
            "week_of_year",
            "month",
            "quarter",
        )
    else:
        candidate_windows = (3, 7)
        calendar_cols = ("month", "day_of_week", "day_of_month")

    max_allowed_warmup = max(1, train_length - min_train_after_warmup)

    lags: list[int] = [1]
    for period in seasonal_periods:
        if period > 1 and period <= max_allowed_warmup and period not in lags:
            lags.append(period)

    windows = tuple(w for w in candidate_windows if 2 <= w <= max_allowed_warmup)
    if not windows and max_allowed_warmup >= 2:
        windows = (min(3, max_allowed_warmup),)

    return FeatureSpec(
        frequency_family=family,
        lags=tuple(sorted(lags)),
        rolling_windows=windows,
        calendar_features=calendar_cols,
    )


def _extract_calendar_columns(
    timestamps: pd.Series,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    """Compute requested calendar features from a datetime Series."""
    dt = pd.to_datetime(timestamps)
    data: dict[str, pd.Series] = {}
    for col in columns:
        if col == "year":
            data[col] = dt.dt.year
        elif col == "month":
            data[col] = dt.dt.month
        elif col == "quarter":
            data[col] = dt.dt.quarter
        elif col == "day_of_week":
            data[col] = dt.dt.dayofweek
        elif col == "day_of_month":
            data[col] = dt.dt.day
        elif col == "week_of_year":
            data[col] = dt.dt.isocalendar().week.astype(int)
        elif col == "hour":
            data[col] = dt.dt.hour
        elif col == "is_weekend":
            data[col] = (dt.dt.dayofweek >= 5).astype(int)
    return pd.DataFrame(data, index=timestamps.index)


def create_features_with_spec(
    df: pd.DataFrame,
    target_column: str,
    timestamp_column: str,
    spec: FeatureSpec,
) -> pd.DataFrame:
    """Build causal lag, shifted-rolling, and calendar features using ``spec``."""
    result = df.copy()
    for lag in spec.lags:
        result[lag_column_name(target_column, lag)] = result[target_column].shift(lag)

    shifted = result[target_column].shift(1)
    for window in spec.rolling_windows:
        result[f"{target_column}_rolling_mean_{window}"] = shifted.rolling(
            window=window
        ).mean()
        result[f"{target_column}_rolling_std_{window}"] = shifted.rolling(
            window=window
        ).std()

    cal_df = _extract_calendar_columns(result[timestamp_column], spec.calendar_features)
    for col in cal_df.columns:
        result[col] = cal_df[col]

    return result


def build_next_step_features(
    history_values: list[float],
    next_timestamp: pd.Timestamp,
    target_column: str,
    spec: FeatureSpec,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for ``next_timestamp`` using only past values.

    Used during recursive multi-step forecasting so train and forecast paths
    share identical causal feature semantics without rebuilding the full table.
    """
    row: dict[str, float | int] = {}
    n = len(history_values)

    for lag in spec.lags:
        row[lag_column_name(target_column, lag)] = (
            float(history_values[-lag]) if n >= lag else float("nan")
        )

    for window in spec.rolling_windows:
        if n >= window:
            window_slice = pd.Series(history_values[-window:], dtype=float)
            row[f"{target_column}_rolling_mean_{window}"] = float(window_slice.mean())
            row[f"{target_column}_rolling_std_{window}"] = float(
                window_slice.std(ddof=1)
            )
        else:
            row[f"{target_column}_rolling_mean_{window}"] = float("nan")
            row[f"{target_column}_rolling_std_{window}"] = float("nan")

    cal_df = _extract_calendar_columns(
        pd.Series([next_timestamp]), spec.calendar_features
    )
    for col in cal_df.columns:
        row[col] = int(cal_df[col].iloc[0])

    return pd.DataFrame([row])


def create_features(
    df: pd.DataFrame,
    target_column: str,
    timestamp_column: str,
) -> pd.DataFrame:
    """Create default forecasting features (backward-compatible helper)."""
    result = create_lag_features(
        df,
        target_column=target_column,
        lags=list(LAGS),
    )

    result = create_rolling_features(
        result,
        target_column=target_column,
        windows=list(ROLLING_WINDOWS),
    )

    result = create_calendar_features(
        result,
        timestamp_column=timestamp_column,
    )

    return result


def create_lag_features(
    df: pd.DataFrame,
    target_column: str,
    lags: list[int],
) -> pd.DataFrame:
    """Create lagged features for a target column."""
    result = df.copy()
    for lag in lags:
        result[lag_column_name(target_column, lag)] = result[target_column].shift(lag)
    return result


def create_rolling_features(
    df: pd.DataFrame,
    target_column: str,
    windows: list[int],
) -> pd.DataFrame:
    """Create rolling statistical features for a target column."""
    result = df.copy()
    for window in windows:
        shifted_target = result[target_column].shift(1)
        result[f"{target_column}_rolling_mean_{window}"] = shifted_target.rolling(
            window=window
        ).mean()
        result[f"{target_column}_rolling_std_{window}"] = shifted_target.rolling(
            window=window
        ).std()
    return result


def create_calendar_features(
    df: pd.DataFrame,
    timestamp_column: str,
) -> pd.DataFrame:
    """Create calendar-based features from a timestamp column."""
    result = df.copy()
    timestamps = pd.to_datetime(result[timestamp_column])

    result["year"] = timestamps.dt.year
    result["month"] = timestamps.dt.month
    result["quarter"] = timestamps.dt.quarter
    result["day_of_week"] = timestamps.dt.dayofweek
    result["day_of_month"] = timestamps.dt.day
    result["week_of_year"] = timestamps.dt.isocalendar().week.astype(int)

    return result
