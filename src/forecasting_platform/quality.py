"""Ingestion, structured quality auditing, and explicit cleaning policies."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting_platform.contracts import (
    AuditIssue,
    ForecastConfig,
    QualityAudit,
)
from forecasting_platform.frequency import build_expected_index, detect_frequency


@dataclass(frozen=True)
class PreparedSeriesResult:
    """Canonicalized series and its before/after quality audits."""

    canonical_df: pd.DataFrame  # columns: ds, y, observed
    audit_before: QualityAudit
    audit_after: QualityAudit
    cleaning_log: tuple[str, ...]
    frequency: str
    dataset_fingerprint: str


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of the input DataFrame."""
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


def _parse_timestamps(
    series: pd.Series,
    timestamp_format: str | None = None,
) -> tuple[pd.Series, list[AuditIssue]]:
    """Parse timestamps strictly, rejecting mixed timezones and ambiguous formats."""
    issues: list[AuditIssue] = []

    if pd.api.types.is_datetime64_any_dtype(series):
        return series, issues

    # Check for mixed timezone offsets in string inputs
    as_str = series.dropna().astype(str).str.strip()
    if timestamp_format is None and not as_str.empty:
        # Detect ambiguous slash dates where some rows have first > 12 and
        # others have second > 12
        slash_parts = as_str.str.extract(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})")
        if not slash_parts.isna().all().all():
            first = pd.to_numeric(slash_parts[0], errors="coerce")
            second = pd.to_numeric(slash_parts[1], errors="coerce")
            has_first_gt_12 = bool((first > 12).any())
            has_second_gt_12 = bool((second > 12).any())
            if has_first_gt_12 and has_second_gt_12:
                issues.append(
                    AuditIssue(
                        code="AMBIGUOUS_DATE_FORMAT",
                        severity="error",
                        count=int(len(as_str)),
                        message=(
                            "Ambiguous mixed slash date formats detected; "
                            "supply an explicit timestamp_format."
                        ),
                        examples=tuple(as_str.head(3).tolist()),
                    )
                )
                return pd.Series(pd.NaT, index=series.index), issues

    try:
        if timestamp_format:
            parsed = pd.to_datetime(series, format=timestamp_format, errors="coerce")
        else:
            parsed = pd.to_datetime(series, errors="coerce")
    except (ValueError, TypeError) as exc:
        issues.append(
            AuditIssue(
                code="MIXED_OR_UNSUPPORTED_TIMEZONE",
                severity="error",
                count=int(len(series)),
                message=(
                    "Timestamps could not be parsed uniformly "
                    f"(e.g. mixed timezones): {exc}"
                ),
                examples=tuple(as_str.head(3).tolist()),
            )
        )
        return pd.Series(pd.NaT, index=series.index), issues

    # Reject object dtype resulting from mixed timezones even without raising
    if parsed.dtype == object:
        issues.append(
            AuditIssue(
                code="MIXED_OR_UNSUPPORTED_TIMEZONE",
                severity="error",
                count=int(len(series)),
                message="Mixed or unsupported timezones detected in timestamp column.",
                examples=tuple(as_str.head(3).tolist()),
            )
        )
        return pd.Series(pd.NaT, index=series.index), issues

    return parsed, issues


def _count_robust_outliers(values: pd.Series) -> int:
    """Count outliers using median/MAD (fallback to IQR if MAD is zero)."""
    clean = values.dropna().to_numpy(dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 8:
        return 0
    median = float(np.median(clean))
    mad = float(np.median(np.abs(clean - median)))
    if mad > 0:
        modified_z = 0.6745 * np.abs(clean - median) / mad
        return int(np.sum(modified_z > 3.5))
    q1, q3 = np.percentile(clean, [25, 75])
    iqr = float(q3 - q1)
    if iqr <= 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(np.sum((clean < lower) | (clean > upper)))


def audit_raw_dataframe(
    df: pd.DataFrame,
    config: ForecastConfig,
    min_rows: int = 0,
) -> tuple[QualityAudit, pd.Series | None, pd.Series | None]:
    """Audit a raw DataFrame without mutating it."""
    issues: list[AuditIssue] = []
    rows = len(df)
    cols = len(df.columns)

    for col_name, code in (
        (config.timestamp_column, "MISSING_TIMESTAMP_COLUMN"),
        (config.target_column, "MISSING_TARGET_COLUMN"),
    ):
        if col_name not in df.columns:
            issues.append(
                AuditIssue(
                    code=code,
                    severity="error",
                    count=1,
                    message=f"Required column '{col_name}' was not found.",
                )
            )

    if issues:
        return (
            QualityAudit(
                original_rows=rows,
                cleaned_rows=rows,
                columns=cols,
                missing_target_values=0,
                non_numeric_targets=0,
                infinite_targets=0,
                invalid_timestamps=0,
                duplicate_timestamps=0,
                missing_periods=0,
                imputed_periods=0,
                outlier_count=0,
                is_sorted=False,
                detected_frequency=None,
                passed=False,
                issues=tuple(issues),
            ),
            None,
            None,
        )

    parsed_ts, ts_issues = _parse_timestamps(
        df[config.timestamp_column],
        timestamp_format=config.timestamp_format,
    )
    issues.extend(ts_issues)

    invalid_timestamps = int(parsed_ts.isna().sum()) if not ts_issues else rows
    if invalid_timestamps and not ts_issues:
        bad_examples = tuple(
            df.loc[parsed_ts.isna(), config.timestamp_column]
            .astype(str)
            .head(3)
            .tolist()
        )
        issues.append(
            AuditIssue(
                code="INVALID_TIMESTAMPS",
                severity="error",
                count=invalid_timestamps,
                message=f"{invalid_timestamps} timestamp value(s) could not be parsed.",
                examples=bad_examples,
            )
        )

    raw_target = df[config.target_column]
    numeric_target = pd.to_numeric(raw_target, errors="coerce")
    non_numeric_mask = numeric_target.isna() & raw_target.notna()
    missing_mask = raw_target.isna()
    inf_mask = np.isinf(numeric_target.fillna(0.0))

    non_numeric_count = int(non_numeric_mask.sum())
    missing_count = int(missing_mask.sum())
    inf_count = int(inf_mask.sum())

    if non_numeric_count:
        issues.append(
            AuditIssue(
                code="NON_NUMERIC_TARGETS",
                severity="error",
                count=non_numeric_count,
                message=f"{non_numeric_count} target value(s) are non-numeric.",
                examples=tuple(
                    raw_target[non_numeric_mask].astype(str).head(3).tolist()
                ),
            )
        )
    if missing_count:
        issues.append(
            AuditIssue(
                code="MISSING_TARGET_VALUES",
                severity="error",
                count=missing_count,
                message=f"{missing_count} target value(s) are missing (NaN).",
            )
        )
    if inf_count:
        issues.append(
            AuditIssue(
                code="INFINITE_TARGETS",
                severity="error",
                count=inf_count,
                message=f"{inf_count} target value(s) are infinite (+/-inf).",
            )
        )

    valid_ts = parsed_ts.dropna()
    duplicate_timestamps = int(valid_ts.duplicated().sum())
    if duplicate_timestamps:
        sev = "error" if config.duplicate_policy == "reject" else "warning"
        dups = valid_ts[valid_ts.duplicated()].astype(str).head(3).tolist()
        issues.append(
            AuditIssue(
                code="DUPLICATE_TIMESTAMPS",
                severity=sev,
                count=duplicate_timestamps,
                message=f"{duplicate_timestamps} duplicate timestamp(s) detected.",
                examples=tuple(dups),
                resolution=(
                    "Rejected by policy."
                    if config.duplicate_policy == "reject"
                    else f"Will aggregate using '{config.duplicate_policy}'."
                ),
            )
        )

    is_sorted = bool(valid_ts.is_monotonic_increasing)
    if not is_sorted and len(valid_ts) > 1:
        issues.append(
            AuditIssue(
                code="UNSORTED_TIMESTAMPS",
                severity="info",
                count=1,
                message="Timestamps are not chronologically sorted; will sort stably.",
                resolution="Sorted chronologically.",
            )
        )

    detected_freq = config.frequency_override
    if detected_freq is None and not valid_ts.empty:
        temp_df = pd.DataFrame({"ds": valid_ts.drop_duplicates().sort_values()})
        detected_freq = detect_frequency(temp_df, "ds")

    missing_periods = 0
    if detected_freq and len(valid_ts.drop_duplicates()) >= 3:
        unique_ts = valid_ts.drop_duplicates().sort_values()
        expected = build_expected_index(unique_ts, detected_freq)
        missing_periods = max(0, len(expected) - len(unique_ts))
        if missing_periods > 0:
            sev = "error" if config.missing_policy == "reject" else "warning"
            issues.append(
                AuditIssue(
                    code="MISSING_PERIODS",
                    severity=sev,
                    count=missing_periods,
                    message=(
                        f"{missing_periods} missing period(s) detected "
                        f"for frequency '{detected_freq}'."
                    ),
                    resolution=(
                        "Rejected by policy."
                        if config.missing_policy == "reject"
                        else (
                            f"Will forward-fill up to "
                            f"max_fill_gap={config.max_fill_gap} "
                            "(excluded from scoring)."
                        )
                    ),
                )
            )

    outlier_count = _count_robust_outliers(numeric_target)
    if outlier_count > 0:
        issues.append(
            AuditIssue(
                code="POTENTIAL_OUTLIERS",
                severity="info",
                count=outlier_count,
                message=(
                    f"{outlier_count} potential outlier(s) flagged via robust "
                    "median/MAD check (retained)."
                ),
                resolution="Flagged only; genuine peaks are preserved.",
            )
        )

    if rows < min_rows:
        issues.append(
            AuditIssue(
                code="INSUFFICIENT_HISTORY",
                severity="error",
                count=rows,
                message=f"At least {min_rows} rows are required; received {rows}.",
            )
        )

    passed = not any(issue.severity == "error" for issue in issues)
    audit = QualityAudit(
        original_rows=rows,
        cleaned_rows=rows,
        columns=cols,
        missing_target_values=missing_count,
        non_numeric_targets=non_numeric_count,
        infinite_targets=inf_count,
        invalid_timestamps=invalid_timestamps,
        duplicate_timestamps=duplicate_timestamps,
        missing_periods=missing_periods,
        imputed_periods=0,
        outlier_count=outlier_count,
        is_sorted=is_sorted,
        detected_frequency=detected_freq,
        passed=passed,
        issues=tuple(issues),
    )
    return audit, parsed_ts, numeric_target


def ingest_and_clean(
    df: pd.DataFrame,
    config: ForecastConfig,
    min_rows: int = 0,
) -> PreparedSeriesResult:
    """Validate, canonicalize (ds, y, observed), and apply cleaning policies."""
    fingerprint = compute_dataset_fingerprint(df)
    audit_before, parsed_ts, numeric_target = audit_raw_dataframe(
        df, config=config, min_rows=min_rows
    )

    if not audit_before.passed or parsed_ts is None or numeric_target is None:
        error_msgs = [i.message for i in audit_before.issues if i.severity == "error"]
        raise ValueError(" ".join(error_msgs))

    cleaning_log: list[str] = []
    canonical = pd.DataFrame(
        {
            "ds": parsed_ts,
            "y": numeric_target.astype(float),
        }
    )

    if not audit_before.is_sorted:
        canonical = canonical.sort_values("ds", kind="stable").reset_index(drop=True)
        cleaning_log.append("Sorted rows chronologically by timestamp.")
    else:
        canonical = canonical.reset_index(drop=True)

    if audit_before.duplicate_timestamps > 0:
        agg_fn = config.duplicate_policy
        before_n = len(canonical)
        canonical = (
            canonical.groupby("ds", as_index=False, sort=True)["y"]
            .agg(agg_fn)
            .reset_index(drop=True)
        )
        cleaning_log.append(
            f"Aggregated {before_n - len(canonical)} duplicate timestamp row(s) "
            f"using '{agg_fn}'."
        )

    canonical["observed"] = True
    freq = audit_before.detected_frequency
    if freq is None:
        freq = detect_frequency(canonical, "ds")
    if freq is None:
        raise ValueError(
            "Could not infer a regular calendar frequency (hourly/daily/monthly). "
            "Supply 'frequency_override' if the series has a known regular cadence."
        )

    imputed_count = 0
    if audit_before.missing_periods > 0:
        expected_idx = build_expected_index(canonical["ds"], freq)
        reindexed = canonical.set_index("ds").reindex(expected_idx)
        reindexed.index.name = "ds"
        reindexed = reindexed.reset_index()
        missing_mask = reindexed["y"].isna()
        imputed_count = int(missing_mask.sum())

        # Check consecutive gap lengths
        if imputed_count > 0:
            is_na = missing_mask.to_numpy()
            max_run = 0
            cur_run = 0
            for flag in is_na:
                if flag:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0
            if max_run > config.max_fill_gap:
                raise ValueError(
                    f"Gap of {max_run} consecutive missing period(s) exceeds "
                    f"max_fill_gap={config.max_fill_gap}."
                )

            reindexed["observed"] = ~missing_mask
            reindexed["y"] = reindexed["y"].ffill()
            if reindexed["y"].isna().any():
                raise ValueError(
                    "Leading missing periods cannot be causally forward-filled."
                )
            canonical = reindexed
            cleaning_log.append(
                f"Forward-filled {imputed_count} missing period(s) "
                f"(max_fill_gap={config.max_fill_gap}); "
                "imputed rows marked observed=False and excluded from scoring."
            )

    if len(canonical) < min_rows:
        raise ValueError(
            f"After cleaning, {len(canonical)} rows remain, "
            f"fewer than required min_rows={min_rows}."
        )

    audit_after = QualityAudit(
        original_rows=audit_before.original_rows,
        cleaned_rows=len(canonical),
        columns=2,
        missing_target_values=0,
        non_numeric_targets=0,
        infinite_targets=0,
        invalid_timestamps=0,
        duplicate_timestamps=0,
        missing_periods=0,
        imputed_periods=imputed_count,
        outlier_count=audit_before.outlier_count,
        is_sorted=True,
        detected_frequency=freq,
        passed=True,
        issues=tuple(i for i in audit_before.issues if i.severity == "info"),
        cleaning_log=tuple(cleaning_log),
    )

    return PreparedSeriesResult(
        canonical_df=canonical,
        audit_before=audit_before,
        audit_after=audit_after,
        cleaning_log=tuple(cleaning_log),
        frequency=freq,
        dataset_fingerprint=fingerprint,
    )


def find_problem_rows(
    df: pd.DataFrame,
    config: ForecastConfig,
    audit: QualityAudit | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return offending rows with issue labels and actionable fix recommendations."""
    if audit is None:
        audit, parsed_ts, numeric_target = audit_raw_dataframe(df, config=config)
    else:
        _, parsed_ts, numeric_target = audit_raw_dataframe(df, config=config)

    recommendations: list[str] = []
    issue_codes = {i.code for i in audit.issues}

    if "AMBIGUOUS_DATE_FORMAT" in issue_codes:
        recommendations.append(
            "Ambiguous slash dates detected: enter an explicit **Timestamp format** "
            "(e.g. `%d/%m/%Y` or `%m/%d/%Y`) in **2. Schema Mapping**."
        )
    if "MIXED_OR_UNSUPPORTED_TIMEZONE" in issue_codes:
        recommendations.append(
            "Mixed/unsupported timezones detected: normalize timestamps to a single "
            "timezone or strip offsets in your CSV before uploading."
        )
    if "INVALID_TIMESTAMPS" in issue_codes:
        recommendations.append(
            "Unparseable timestamps found: fix malformed date strings or supply the "
            "matching **Timestamp format** in **2. Schema Mapping**."
        )
    if "DUPLICATE_TIMESTAMPS" in issue_codes and config.duplicate_policy == "reject":
        recommendations.append(
            "Duplicate timestamps found: set **Duplicate timestamps** to `mean` or "
            "`sum` in **3. Cleaning Policies**, or deduplicate your CSV."
        )
    if "MISSING_PERIODS" in issue_codes and config.missing_policy == "reject":
        recommendations.append(
            "Missing calendar periods detected: set **Missing periods** to `ffill` "
            "and adjust **Max consecutive forward-fill gap** in "
            "**3. Cleaning Policies**."
        )
    if "MISSING_TARGET_VALUES" in issue_codes or "NON_NUMERIC_TARGETS" in issue_codes:
        recommendations.append(
            "Missing or non-numeric target values found: fill or remove the invalid "
            "target cells shown in the Error Rows table."
        )
    if "INFINITE_TARGETS" in issue_codes:
        recommendations.append(
            "Infinite (`inf`/`-inf`) target values found: replace or remove them "
            "in your CSV."
        )
    if audit.detected_frequency is None:
        recommendations.append(
            "Frequency could not be auto-detected: enter a cadence (e.g. `10min`, "
            "`h`, `D`, `MS`) in **Frequency override** under "
            "**4. Forecast & Evaluation**."
        )

    if (
        config.timestamp_column not in df.columns
        or config.target_column not in df.columns
        or parsed_ts is None
        or numeric_target is None
    ):
        return pd.DataFrame(), recommendations

    row_issues: list[pd.DataFrame] = []

    def _collect(mask: pd.Series, issue_type: str, fix: str) -> None:
        if mask.any():
            sub = df.loc[mask].copy()
            sub.insert(0, "csv_row", (sub.index + 2).astype(int))
            sub.insert(1, "issue_type", issue_type)
            sub["recommendation"] = fix
            row_issues.append(sub)

    _collect(
        parsed_ts.isna(),
        "INVALID_TIMESTAMP",
        "Fix timestamp string or set Timestamp format.",
    )
    _collect(
        df[config.target_column].isna(),
        "MISSING_TARGET",
        "Provide a numeric target value or remove row.",
    )
    non_num = numeric_target.isna() & df[config.target_column].notna()
    _collect(
        non_num,
        "NON_NUMERIC_TARGET",
        "Replace non-numeric text with a valid number.",
    )
    inf_mask = np.isinf(numeric_target.fillna(0.0))
    _collect(
        inf_mask,
        "INFINITE_TARGET",
        "Replace +/-inf with a finite number.",
    )

    dup_mask = parsed_ts.notna() & parsed_ts.duplicated(keep=False)
    _collect(
        dup_mask,
        "DUPLICATE_TIMESTAMP",
        "Set Duplicate timestamps policy to 'mean'/'sum' or deduplicate.",
    )

    if not row_issues:
        return pd.DataFrame(), recommendations

    combined = pd.concat(row_issues, ignore_index=True)
    return combined.sort_values("csv_row").reset_index(drop=True), recommendations
