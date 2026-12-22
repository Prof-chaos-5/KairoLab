"""Calendar-aware frequency detection, gap analysis, and seasonality candidates."""

from __future__ import annotations

import numpy as np
import pandas as pd

_HOURLY_PREFIXES = ("h", "H")
_DAILY_PREFIXES = ("D", "B")
_MONTHLY_PREFIXES = ("MS", "ME", "M")


def detect_frequency(
    df: pd.DataFrame,
    timestamp_column: str,
) -> str | None:
    """Detect the frequency of a time-series dataset."""
    timestamps = pd.to_datetime(df[timestamp_column]).sort_values()
    if len(timestamps) < 3:
        return None
    freq = pd.infer_freq(timestamps)
    if freq is not None:
        return freq
    # If there are missing periods on an otherwise regular grid, infer from mode gap
    diffs = timestamps.diff().dropna()
    if diffs.empty:
        return None
    mode_diff = diffs.mode().iloc[0]
    if mode_diff == pd.Timedelta(hours=1):
        # Verify all diffs are positive integer multiples of 1 hour
        if ((diffs % pd.Timedelta(hours=1)) == pd.Timedelta(0)).all():
            return "h"
    elif mode_diff == pd.Timedelta(days=1):
        if ((diffs % pd.Timedelta(days=1)) == pd.Timedelta(0)).all():
            return "D"
    return None


def normalize_frequency_family(freq: str | None) -> str:
    """Map a pandas frequency string to a canonical family: hourly, daily, monthly, or other."""
    if not freq:
        return "other"
    base = freq.split("-")[0].lstrip("0123456789")
    if base in _HOURLY_PREFIXES:
        return "hourly"
    if base in _DAILY_PREFIXES:
        return "daily"
    if base in _MONTHLY_PREFIXES:
        return "monthly"
    return "other"


def infer_step(
    df: pd.DataFrame,
    timestamp_column: str,
    frequency_override: str | None = None,
) -> str | pd.Timedelta:
    """Return the spacing used to generate future timestamps.

    Uses ``frequency_override`` if provided, else pandas ``infer_freq`` when
    possible, and otherwise falls back to the median gap between observations.
    """
    if frequency_override:
        return frequency_override

    timestamps = pd.to_datetime(df[timestamp_column])

    if len(timestamps) >= 3:
        frequency = pd.infer_freq(timestamps)
        if frequency is not None:
            return frequency

    gaps = timestamps.diff().dropna()
    if gaps.empty:
        raise ValueError("At least two timestamps are required to infer a step.")

    return pd.Timedelta(gaps.median())


def build_expected_index(
    timestamps: pd.Series,
    freq: str,
) -> pd.DatetimeIndex:
    """Build a complete calendar-aware DatetimeIndex from min to max timestamp."""
    start = timestamps.min()
    end = timestamps.max()
    return pd.date_range(start=start, end=end, freq=freq)


def future_date_range(
    last_timestamp: pd.Timestamp,
    horizon: int,
    step: str | pd.Timedelta,
) -> pd.DatetimeIndex:
    """Generate ``horizon`` future timestamps strictly after ``last_timestamp``."""
    if horizon <= 0:
        raise ValueError("horizon must be greater than zero.")
    return pd.date_range(start=last_timestamp, periods=horizon + 1, freq=step)[1:]


def candidate_seasonal_periods(freq: str | None) -> tuple[int, ...]:
    """Return candidate seasonal periods for a detected or overridden frequency."""
    family = normalize_frequency_family(freq)
    if family == "hourly":
        return (24, 168)
    if family == "daily":
        return (7, 365)
    if family == "monthly":
        return (12,)
    return ()


def confirm_seasonal_periods(
    y_train: np.ndarray | pd.Series,
    candidates: tuple[int, ...],
    override: int | None = None,
    min_cycles: int = 2,
    acf_threshold: float = 0.2,
) -> tuple[int, ...]:
    """Confirm seasonal periods using training-only autocorrelation and history length.

    If ``override`` is provided and valid (> 1 and < len(y_train) // 2), it is
    returned directly.
    """
    values = np.asarray(y_train, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)

    if override is not None:
        if override > 1 and n >= max(min_cycles * override, override + 2):
            return (int(override),)
        return ()

    if n < 4 or not candidates:
        return ()

    # Detrend via first difference if series has strong trend, and also check raw ACF
    centered = values - np.mean(values)
    denom = float(np.dot(centered, centered))
    diff = np.diff(values)
    diff_centered = diff - np.mean(diff)
    diff_denom = float(np.dot(diff_centered, diff_centered))

    confirmed: list[int] = []
    for period in candidates:
        if period <= 1 or n < min_cycles * period:
            continue
        acf_raw = (
            float(np.dot(centered[:-period], centered[period:]) / denom)
            if denom > 0
            else 0.0
        )
        acf_diff = (
            float(np.dot(diff_centered[:-period], diff_centered[period:]) / diff_denom)
            if diff_denom > 0 and len(diff_centered) > period
            else 0.0
        )
        if max(acf_raw, acf_diff) >= acf_threshold:
            confirmed.append(period)

    return tuple(confirmed)
