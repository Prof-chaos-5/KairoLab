"""Core configuration and result contracts for KairoLab."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import pandas as pd

DuplicatePolicy = Literal["reject", "mean", "sum"]
MissingPolicy = Literal["reject", "ffill"]
IssueSeverity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for a KairoLab forecasting run."""

    timestamp_column: str
    target_column: str
    group_columns: tuple[str, ...] = ()
    timestamp_format: str | None = None
    frequency_override: str | None = None
    seasonal_period_override: int | None = None
    horizon: int = 14
    holdout_size: int | None = None
    folds: int = 3
    seed: int = 42
    duplicate_policy: DuplicatePolicy = "reject"
    missing_policy: MissingPolicy = "reject"
    max_fill_gap: int = 3
    candidate_models: tuple[str, ...] | None = None
    nonnegative_target: bool = False
    interval_level: float | None = 0.80
    max_groups: int = 50

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class AuditIssue:
    """Structured data quality issue detected during ingestion or cleaning."""

    code: str
    severity: IssueSeverity
    count: int
    message: str
    examples: tuple[str, ...] = ()
    resolution: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class QualityAudit:
    """Structured audit report before or after explicit cleaning."""

    original_rows: int
    cleaned_rows: int
    columns: int
    missing_target_values: int
    non_numeric_targets: int
    infinite_targets: int
    invalid_timestamps: int
    duplicate_timestamps: int
    missing_periods: int
    imputed_periods: int
    outlier_count: int
    is_sorted: bool
    detected_frequency: str | None
    passed: bool
    issues: tuple[AuditIssue, ...] = ()
    cleaning_log: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["issues"] = [issue.to_dict() for issue in self.issues]
        return data


@dataclass(frozen=True)
class MetricSummary:
    """Evaluation metrics for a model on validation folds or holdout."""

    model_name: str
    rmse: float
    mae: float
    mape: float | None = None
    mape_coverage: int = 0
    mase: float | None = None
    baseline_skill_pct: float | None = None
    n_observations: int = 0
    n_folds: int = 0
    per_horizon_rmse: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class SkippedModel:
    """Record of a candidate model that was skipped or failed."""

    model_name: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class IntervalSummary:
    """Empirical prediction interval calibration and holdout diagnostics."""

    level: float
    calibration_samples: int
    holdout_coverage: float | None
    mean_width: float | None
    note: str = "Empirical out-of-fold conformal estimate, not a guarantee."

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class GroupFailure:
    """Record of a group series that failed validation or forecasting."""

    series_id: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class RunResult:
    """Complete structured output from a KairoLab forecasting run."""

    run_id: str
    dataset_fingerprint: str
    config: ForecastConfig
    warnings: tuple[str, ...]
    audit_before: QualityAudit
    audit_after: QualityAudit
    cleaning_log: tuple[str, ...]
    frequency: str
    seasonal_candidates: tuple[int, ...]
    confirmed_seasonal_periods: tuple[int, ...]
    feature_metadata: dict[str, Any]
    validation_scores: tuple[MetricSummary, ...]
    selected_model: str
    skipped_models: tuple[SkippedModel, ...]
    holdout_predictions: pd.DataFrame
    holdout_metrics: tuple[MetricSummary, ...]
    future_predictions: pd.DataFrame
    runtime_seconds: float
    interval_summary: IntervalSummary | None = None


@dataclass(frozen=True)
class GroupedRunResult:
    """Structured output for independent grouped forecasting."""

    run_id: str
    dataset_fingerprint: str
    config: ForecastConfig
    group_results: dict[str, RunResult]
    failed_groups: tuple[GroupFailure, ...]
    summary_table: pd.DataFrame
    runtime_seconds: float
