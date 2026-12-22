"""Structured audit, leaderboard, and forecast export helpers."""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd

from forecasting_platform.contracts import RunResult

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """Escape spreadsheet formula-like string values in CSV exports."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with formula-like text cells escaped."""
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(sanitize_csv_cell)
    return safe


def dataframe_to_safe_csv(df: pd.DataFrame) -> str:
    """Serialize a DataFrame to CSV with formula-injection protection."""
    return sanitize_dataframe_for_csv(df).to_csv(index=False)


def build_run_manifest(result: RunResult) -> dict[str, Any]:
    """Build a JSON-serializable manifest of run configuration, audit, and results."""
    return {
        "run_id": result.run_id,
        "dataset_fingerprint": result.dataset_fingerprint,
        "config": result.config.to_dict(),
        "frequency": result.frequency,
        "seasonal_candidates": list(result.seasonal_candidates),
        "confirmed_seasonal_periods": list(result.confirmed_seasonal_periods),
        "feature_metadata": result.feature_metadata,
        "warnings": list(result.warnings),
        "audit_before": result.audit_before.to_dict(),
        "audit_after": result.audit_after.to_dict(),
        "cleaning_log": list(result.cleaning_log),
        "selected_model": result.selected_model,
        "validation_scores": [m.to_dict() for m in result.validation_scores],
        "holdout_metrics": [m.to_dict() for m in result.holdout_metrics],
        "skipped_models": [s.to_dict() for s in result.skipped_models],
        "interval_summary": (
            result.interval_summary.to_dict() if result.interval_summary else None
        ),
        "runtime_seconds": result.runtime_seconds,
    }


def export_manifest_json(result: RunResult) -> str:
    """Serialize the run manifest and audit report as formatted JSON."""
    return json.dumps(build_run_manifest(result), indent=2, default=str)


def validation_leaderboard_dataframe(result: RunResult) -> pd.DataFrame:
    """Convert validation scores into a tabular DataFrame."""
    return pd.DataFrame([m.to_dict() for m in result.validation_scores])


def holdout_leaderboard_dataframe(result: RunResult) -> pd.DataFrame:
    """Convert holdout metrics into a tabular DataFrame."""
    return pd.DataFrame([m.to_dict() for m in result.holdout_metrics])


def export_html_report(result: RunResult) -> str:
    """Render a self-contained, HTML-escaped audit and forecast report."""

    def _esc(val: Any) -> str:
        return html.escape(str(val))

    val_rows = "".join(
        f"<tr><td>{_esc(m.model_name)}</td><td>{m.rmse:.4f}</td>"
        f"<td>{m.mae:.4f}</td>"
        f"<td>{f'{m.mase:.3f}' if m.mase is not None else 'n/a'}</td>"
        f"<td>{f'{m.baseline_skill_pct:+.1f}%' if m.baseline_skill_pct is not None else 'n/a'}</td></tr>"
        for m in result.validation_scores
    )
    hold_rows = "".join(
        f"<tr><td>{_esc(m.model_name)}</td><td>{m.rmse:.4f}</td>"
        f"<td>{m.mae:.4f}</td>"
        f"<td>{f'{m.mase:.3f}' if m.mase is not None else 'n/a'}</td>"
        f"<td>{f'{m.baseline_skill_pct:+.1f}%' if m.baseline_skill_pct is not None else 'n/a'}</td></tr>"
        for m in result.holdout_metrics
    )
    future_rows = "".join(
        f"<tr><td>{_esc(row['ds'])}</td><td>{row['horizon_step']}</td>"
        f"<td>{row['prediction']:.4f}</td></tr>"
        for _, row in result.future_predictions.iterrows()
    )
    interval_html = ""
    if result.interval_summary is not None:
        cov = (
            f"{result.interval_summary.holdout_coverage:.1%}"
            if result.interval_summary.holdout_coverage is not None
            else "n/a"
        )
        width = (
            f"{result.interval_summary.mean_width:.3f}"
            if result.interval_summary.mean_width is not None
            else "n/a"
        )
        interval_html = (
            f"<p><strong>Prediction Intervals ({result.interval_summary.level:.0%}):</strong> "
            f"Holdout empirical coverage = {cov}, mean width = {width} "
            f"({_esc(result.interval_summary.note)})</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>KairoLab Report - {_esc(result.run_id)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #1f2937; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.45rem 0.65rem; text-align: left; }}
th {{ background: #f3f4f6; }}
</style>
</head>
<body>
<h1>KairoLab Forecast &amp; Audit Report</h1>
<p><strong>Run ID:</strong> {_esc(result.run_id)} |
<strong>Fingerprint:</strong> {_esc(result.dataset_fingerprint)} |
<strong>Frequency:</strong> {_esc(result.frequency)} |
<strong>Selected Model:</strong> {_esc(result.selected_model)}</p>
<p><strong>Rows:</strong> {result.audit_before.original_rows} raw &rarr;
{result.audit_after.cleaned_rows} cleaned
(imputed={result.audit_after.imputed_periods},
outliers={result.audit_after.outlier_count})</p>
{interval_html}
<h2>Validation Leaderboard (Fixed-Origin)</h2>
<table><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>MASE</th><th>Skill</th></tr>{val_rows}</table>
<h2>Untouched Holdout Metrics</h2>
<table><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>MASE</th><th>Skill</th></tr>{hold_rows}</table>
<h2>Future Forecast ({_esc(result.selected_model)})</h2>
<table><tr><th>Timestamp</th><th>Step</th><th>Prediction</th></tr>{future_rows}</table>
</body>
</html>"""
