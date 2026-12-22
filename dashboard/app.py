"""KairoLab — Adaptive Time-Series Intelligence Workbench."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from forecasting_platform.contracts import ForecastConfig, RunResult  # noqa: E402
from forecasting_platform.pipeline import (  # noqa: E402
    run_grouped_kairolab_pipeline,
    run_kairolab_pipeline,
)
from forecasting_platform.quality import audit_raw_dataframe  # noqa: E402
from forecasting_platform.reporting import (  # noqa: E402
    dataframe_to_safe_csv,
    export_html_report,
    export_manifest_json,
    holdout_leaderboard_dataframe,
    validation_leaderboard_dataframe,
)

SAMPLE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"

st.set_page_config(
    page_title="KairoLab — Time-Series Workbench",
    page_icon="📈",
    layout="wide",
)

st.title("KairoLab")
st.caption(
    "Adaptive time-series intelligence platform: from raw data to reliable, "
    "leak-free fixed-origin forecasts."
)

with st.expander("Quick Guide: Controls, Formats & Methodology"):
    st.markdown(
        """
        **Sidebar Controls:**
        - **Schema Mapping:** Pick your `Timestamp column` and numeric `Target column`.
          Add `Grouping columns` (e.g., `store`, `region`) to run each group independently.
        - **Timestamp format:** Leave blank for ISO dates (`2020-01-01 00:10:00`).
          Supply a format like `%d/%m/%Y` or `%Y-%m-%d %H:%M:%S` if dates are ambiguous.
        - **Duplicate timestamps:** `reject` stops on duplicates; `mean` or `sum` aggregates
          same-timestamp rows before modeling.
        - **Missing periods:** `reject` stops on calendar gaps; `ffill` forward-fills up to
          `Max consecutive forward-fill gap` periods (imputed rows are excluded from scoring).
        - **Frequency override:** Leave blank for auto-detection (`h`, `D`, `MS`, `ME`).
          For sub-hourly or gappy series, enter a pandas alias like `5min`, `10min`, `15min`,
          `30min`, `h`, `D`, or `MS`.
        - **Seasonal period override:** `0` auto-confirms seasonality from training history
          (`24/168` hourly, `7/365` daily, `12` monthly). Set e.g. `144` for daily cycles on
          10-minute data.

        **Evaluation & Privacy:**
        - **Leak-Free Fixed-Origin Evaluation:** A chronological holdout is reserved before
          tuning. Validation folds and holdout forecasts never see future actuals.
        - **Empirical Intervals:** Calibrated from out-of-fold validation residuals
          (estimates, not guarantees).
        - **Session Privacy:** Uploaded data stays in-memory in your local session.
        """
    )


def _render_single_result(
    result: RunResult,
    raw_df: pd.DataFrame,
    timestamp_col: str,
    target_col: str,
    timestamp_format: str | None,
) -> None:
    if result.warnings:
        for w in result.warnings:
            st.warning(w)
    if result.cleaning_log:
        st.info("Cleaning applied: " + " | ".join(result.cleaning_log))

    st.success(
        f"Run `{result.run_id}` completed in {result.runtime_seconds:.2f}s — "
        f"Selected model: **{result.selected_model}** "
        f"(freq=`{result.frequency}`, "
        f"confirmed seasons={list(result.confirmed_seasonal_periods)})"
    )

    if result.interval_summary is not None:
        cov = (
            f"{result.interval_summary.holdout_coverage:.1%}"
            if result.interval_summary.holdout_coverage is not None
            else "n/a"
        )
        width = (
            f"{result.interval_summary.mean_width:.2f}"
            if result.interval_summary.mean_width is not None
            else "n/a"
        )
        st.caption(
            f"Empirical {result.interval_summary.level:.0%} prediction intervals: "
            f"holdout coverage={cov}, mean width={width} "
            f"({result.interval_summary.note})"
        )

    st.subheader("2. Validation & Holdout Benchmarks")
    col_val, col_hold = st.columns(2)
    with col_val:
        st.markdown("**Rolling Fixed-Origin Validation (Selection)**")
        st.dataframe(validation_leaderboard_dataframe(result), use_container_width=True)
    with col_hold:
        st.markdown("**Untouched Chronological Holdout (Final Check)**")
        st.dataframe(holdout_leaderboard_dataframe(result), use_container_width=True)

    if result.skipped_models:
        st.caption(
            "Skipped/failed candidates: "
            + ", ".join(f"{s.model_name} ({s.reason})" for s in result.skipped_models)
        )

    st.subheader("3. Historical, Holdout, and Future Forecast")
    holdout_df = result.holdout_predictions
    future_df = result.future_predictions
    hist_plot_df = (
        pd.DataFrame(
            {
                "ds": pd.to_datetime(
                    raw_df[timestamp_col], format=timestamp_format, errors="coerce"
                ),
                "y": pd.to_numeric(raw_df[target_col], errors="coerce"),
            }
        )
        .dropna()
        .sort_values("ds")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_plot_df["ds"],
            y=hist_plot_df["y"],
            mode="lines",
            name="Observed History",
            line={"color": "#1f77b4", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=holdout_df["ds"],
            y=holdout_df["prediction"],
            mode="lines+markers",
            name=f"Holdout Forecast ({result.selected_model})",
            line={"color": "#ff7f0e", "width": 2, "dash": "dash"},
        )
    )
    if "lower" in future_df.columns and "upper" in future_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([future_df["ds"], future_df["ds"].iloc[::-1]]),
                y=pd.concat([future_df["upper"], future_df["lower"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(44, 160, 44, 0.15)",
                line={"color": "rgba(255,255,255,0)"},
                name="Empirical Interval (Estimate)",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=future_df["ds"],
            y=future_df["prediction"],
            mode="lines+markers",
            name=f"Future Forecast ({result.selected_model})",
            line={"color": "#2ca02c", "width": 2.5},
        )
    )
    fig.update_layout(
        xaxis_title=timestamp_col,
        yaxis_title=target_col,
        hovermode="x unified",
        height=460,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("4. Downloadable Reports & Exports")
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.download_button(
        "Audit & Manifest (JSON)",
        data=export_manifest_json(result),
        file_name=f"kairolab_manifest_{result.run_id}.json",
        mime="application/json",
    )
    e2.download_button(
        "HTML Audit Report",
        data=export_html_report(result),
        file_name=f"kairolab_report_{result.run_id}.html",
        mime="text/html",
    )
    e3.download_button(
        "Validation Leaderboard (CSV)",
        data=dataframe_to_safe_csv(validation_leaderboard_dataframe(result)),
        file_name=f"kairolab_validation_{result.run_id}.csv",
        mime="text/csv",
    )
    e4.download_button(
        "Holdout Predictions (CSV)",
        data=dataframe_to_safe_csv(holdout_df),
        file_name=f"kairolab_holdout_{result.run_id}.csv",
        mime="text/csv",
    )
    e5.download_button(
        "Future Forecast (CSV)",
        data=dataframe_to_safe_csv(future_df),
        file_name=f"kairolab_future_{result.run_id}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Sidebar: Data Source & Configuration
# ---------------------------------------------------------------------------
st.sidebar.header("1. Data Source")
use_sample = st.sidebar.checkbox(
    "Use bundled sample dataset (sample_sales.csv)",
    value=True,
)
uploaded_file = st.sidebar.file_uploader(
    "Or upload CSV / Excel",
    type=["csv", "xlsx", "xls"],
)

raw_df: pd.DataFrame | None = None
if uploaded_file is not None:
    if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(uploaded_file)
    else:
        raw_df = pd.read_csv(uploaded_file)
elif use_sample and SAMPLE_DATA_PATH.exists():
    raw_df = pd.read_csv(SAMPLE_DATA_PATH)

if raw_df is None:
    st.info(
        "Upload a CSV/Excel file or enable the bundled sample dataset in the sidebar."
    )
    st.stop()

columns = list(raw_df.columns)
default_ts = "date" if "date" in columns else columns[0]
default_target = "sales" if "sales" in columns else columns[min(1, len(columns) - 1)]

st.sidebar.header("2. Schema Mapping")
timestamp_col = st.sidebar.selectbox(
    "Timestamp column",
    options=columns,
    index=columns.index(default_ts),
    help="Column containing dates or timestamps.",
)
target_col = st.sidebar.selectbox(
    "Numeric target column",
    options=columns,
    index=columns.index(default_target),
    help="Numeric column you want to forecast.",
)
group_cols = st.sidebar.multiselect(
    "Optional grouping columns (independent per group)",
    options=[c for c in columns if c not in (timestamp_col, target_col)],
    default=[],
    help="Run an independent pipeline per group (e.g. store or product) with no cross-group leakage.",
)
timestamp_fmt = st.sidebar.text_input(
    "Timestamp format (optional, e.g. %Y-%m-%d)",
    value="",
    help="Optional strptime format (e.g. %d/%m/%Y or %Y-%m-%d %H:%M:%S). Leave blank for ISO dates.",
)

st.sidebar.header("3. Cleaning Policies")
duplicate_policy = st.sidebar.selectbox(
    "Duplicate timestamps",
    options=["reject", "mean", "sum"],
    index=0,
    help="reject: fail on duplicate timestamps; mean/sum: aggregate duplicate rows.",
)
missing_policy = st.sidebar.selectbox(
    "Missing periods",
    options=["reject", "ffill"],
    index=0,
    help="reject: fail on calendar gaps; ffill: causal forward-fill (imputed rows are not scored).",
)
max_fill_gap = st.sidebar.number_input(
    "Max consecutive forward-fill gap",
    min_value=1,
    max_value=30,
    value=3,
    help="Maximum consecutive missing periods allowed when Missing periods = ffill.",
)

st.sidebar.header("4. Forecast & Evaluation")
horizon = st.sidebar.slider(
    "Forecast horizon (periods)",
    min_value=1,
    max_value=90,
    value=14,
    help="Number of future periods to forecast (also sets the default holdout length).",
)
folds = st.sidebar.slider(
    "Validation folds",
    min_value=1,
    max_value=5,
    value=3,
    help="Number of expanding-window fixed-origin folds used to select the best model.",
)
interval_choice = st.sidebar.selectbox(
    "Empirical prediction interval",
    options=["80%", "95%", "None"],
    index=0,
    help="Out-of-fold conformal prediction interval level (empirical estimate, not a guarantee).",
)
interval_level = {"80%": 0.80, "95%": 0.95, "None": None}[interval_choice]
freq_override = st.sidebar.text_input(
    "Frequency override (optional: 10min, h, D, MS)",
    value="",
    help="Pandas offset alias when auto-detection fails (e.g. 5min, 10min, 15min, h, D, MS, ME).",
)
season_override_raw = st.sidebar.number_input(
    "Seasonal period override (0 = auto)",
    min_value=0,
    max_value=366,
    value=0,
    help="0 auto-detects seasonality (24/168 hourly, 7/365 daily, 12 monthly). Set >1 to override.",
)
nonnegative_target = st.sidebar.checkbox(
    "Enforce non-negative forecasts",
    value=False,
    help="Clip predictions and lower bounds at 0.0 during both evaluation and forecasting.",
)
all_models = [
    "naive",
    "seasonal_naive",
    "drift",
    "ets",
    "random_forest",
    "random_forest_differenced",
]
selected_candidates = st.sidebar.multiselect(
    "Candidate models",
    options=all_models,
    default=all_models,
    help="Models compared on fixed-origin validation folds; lowest RMSE wins.",
)

config = ForecastConfig(
    timestamp_column=timestamp_col,
    target_column=target_col,
    group_columns=tuple(group_cols),
    timestamp_format=timestamp_fmt.strip() or None,
    frequency_override=freq_override.strip() or None,
    seasonal_period_override=(
        int(season_override_raw) if season_override_raw > 0 else None
    ),
    horizon=int(horizon),
    holdout_size=int(horizon),
    folds=int(folds),
    duplicate_policy=duplicate_policy,  # type: ignore[arg-type]
    missing_policy=missing_policy,  # type: ignore[arg-type]
    max_fill_gap=int(max_fill_gap),
    candidate_models=tuple(selected_candidates) if selected_candidates else None,
    nonnegative_target=nonnegative_target,
    interval_level=interval_level,
)

# ---------------------------------------------------------------------------
# Quality Audit Preview (single-series)
# ---------------------------------------------------------------------------
st.subheader("1. Data Quality Audit")
if not group_cols:
    raw_audit, _, _ = audit_raw_dataframe(raw_df, config=config)
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Raw Rows", raw_audit.original_rows)
    q2.metric("Detected Freq", raw_audit.detected_frequency or "Unknown")
    q3.metric("Duplicates", raw_audit.duplicate_timestamps)
    q4.metric("Missing Periods", raw_audit.missing_periods)
    q5.metric("Flagged Outliers", raw_audit.outlier_count)
    if raw_audit.issues:
        st.dataframe(
            pd.DataFrame([issue.to_dict() for issue in raw_audit.issues]),
            use_container_width=True,
        )
    else:
        st.success("No data quality issues detected in raw input.")
else:
    st.info(
        f"Grouped mode active on `{', '.join(group_cols)}`. "
        "Each group will be audited, modeled, and evaluated independently."
    )

with st.expander("Raw Data Preview"):
    st.dataframe(raw_df.head(10), use_container_width=True)

# ---------------------------------------------------------------------------
# Run Pipeline
# ---------------------------------------------------------------------------
if st.button("Run KairoLab Forecast", type="primary"):
    try:
        with st.spinner("Auditing, backtesting fixed-origin folds, and forecasting..."):
            if group_cols:
                grouped_res = run_grouped_kairolab_pipeline(raw_df, config)
                st.session_state["grouped_res"] = grouped_res
                st.session_state.pop("single_res", None)
            else:
                single_res = run_kairolab_pipeline(raw_df, config)
                st.session_state["single_res"] = single_res
                st.session_state.pop("grouped_res", None)
    except ValueError as exc:
        st.error(f"Pipeline stopped: {exc}")

if "single_res" in st.session_state:
    _render_single_result(
        st.session_state["single_res"],
        raw_df=raw_df,
        timestamp_col=timestamp_col,
        target_col=target_col,
        timestamp_format=config.timestamp_format,
    )
elif "grouped_res" in st.session_state:
    gres = st.session_state["grouped_res"]
    st.success(
        f"Grouped run `{gres.run_id}` completed in {gres.runtime_seconds:.2f}s — "
        f"{len(gres.group_results)} succeeded, {len(gres.failed_groups)} failed."
    )
    st.subheader("Per-Group Summary Leaderboard (Comparable Normalized Metrics)")
    st.dataframe(gres.summary_table, use_container_width=True)
    if gres.failed_groups:
        st.warning(
            "Failed groups: "
            + ", ".join(f"{g.series_id} ({g.reason})" for g in gres.failed_groups)
        )
    chosen_group = st.selectbox(
        "Inspect group details",
        options=list(gres.group_results.keys()),
    )
    group_mask = pd.Series(True, index=raw_df.index)
    parts = chosen_group.split(" | ") if len(group_cols) > 1 else [chosen_group]
    for col, val in zip(group_cols, parts, strict=True):
        group_mask &= raw_df[col].astype(str) == val
    _render_single_result(
        gres.group_results[chosen_group],
        raw_df=raw_df.loc[group_mask],
        timestamp_col=timestamp_col,
        target_col=target_col,
        timestamp_format=config.timestamp_format,
    )
