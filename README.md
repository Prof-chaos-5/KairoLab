# KairoLab — Adaptive Time-Series Intelligence Platform

> From raw temporal data to reliable, leak-free fixed-origin forecasts.

## Overview

KairoLab is a domain-agnostic time-series forecasting workbench that takes structured temporal data through:

1. **Explicit Schema Mapping & Quality Auditing:** Validates timestamps, numeric targets, duplicates, missing periods, infinities, and robust MAD/IQR outliers without silently mutating data, plus an interactive error-row inspector with fix recommendations.
2. **Calendar-Aware Frequency & Seasonality:** Detects hourly (`h`), daily (`D`), and monthly (`MS`/`ME`) cadences (with `frequency_override` for `B`, `5min`, `10min`, `15min`, `30min`, etc.), confirms candidate seasonal periods (`24/168`, `7/365`, `12`) on training history only, and preserves calendar offsets in future forecasts.
3. **Causal Feature Engineering:** Builds frequency-adaptive lag, shifted-rolling (`shift(1)`), and calendar features using a shared causal builder for both training and recursive multi-step forecasting.
4. **Leak-Free Fixed-Origin Evaluation:** Reserves an untouched chronological outer holdout before tuning, runs expanding-window fixed-origin multi-step backtests on pre-holdout history only, selects the lowest validation RMSE (deterministic tie-break favoring simpler models), evaluates on the untouched holdout, and refits on full history for future forecasting.
5. **Empirical Prediction Intervals & Grouped Forecasting:** Calibrates horizon-specific out-of-fold conformal intervals (reported as empirical estimates, not guarantees) and supports independent per-group forecasting with normalized metrics.
6. **Workbench, API & Safe Exports:** Interactive Streamlit + Plotly UI (`dashboard/app.py`), FastAPI endpoint (`POST /kairolab/forecast`), HTML audit report, manifest JSON, and formula-escaped CSV exports.

## Supported Input Types & Requirements

- **File formats:** CSV and Excel (`.xlsx`, `.xls`) in the Streamlit UI; CSV, Excel, and Parquet in `load_data()`.
- **Schema:** At least one timestamp column and one numeric target column per run, plus optional grouping columns (`group_columns`).
- **Timestamps:** ISO-8601 dates parse automatically; supply `timestamp_format` (e.g. `%d/%m/%Y`) for ambiguous slash dates. Mixed or unsupported timezones are rejected.
- **Cadences:** Auto-detects `h`, `D`, `MS`, `ME`; use `frequency_override` for business days (`B`) or sub-hourly series (`10min`, `15min`, etc.).

## Quickstart

```powershell
# Run full test suite (68 tests)
$env:PYTHONPATH="src"; python -m pytest -q

# Run multi-frequency benchmarks
$env:PYTHONPATH="src"; python scripts/run_benchmarks.py

# Launch Streamlit workbench
python -m streamlit run dashboard/app.py

# Launch FastAPI server
$env:PYTHONPATH="src"; python -m fastapi run src/forecasting_platform/api/main.py --port 8000
```

### Docker

```powershell
docker build -t kairolab .

# FastAPI (default, port 8000)
docker run --rm -p 8000:8000 kairolab

# Streamlit workbench (port 8501)
docker run --rm -p 8501:8501 kairolab python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501
```

## Measured Benchmarks (`scripts/run_benchmarks.py`)

| Dataset | Frequency | Horizon | Selected Model | Validation RMSE | Holdout RMSE | Holdout Skill vs Naive |
| - | - | - | - | - | - | - |
| `data/sample_sales.csv` (365 rows) | `D` | 14 | `ets` | 7.218 | 5.458 | +37.6% |
| Monthly Airline-Style Fixture (144 rows) | `MS` | 12 | `ets` | 8.954 | 12.292 | +88.0% |
| Hourly Demand Fixture (672 rows) | `h` | 24 | `random_forest_differenced` | 4.243 | 8.240 | +85.1% |

## Limitations

- Single numeric target per run (no exogenous covariates, causal inference, or global cross-series learning).
- `ETSAdapter` uses a pure NumPy/SciPy L-BFGS-B implementation (SES, damped Holt, additive Holt-Winters) so it requires no `statsmodels` dependency.
- Empirical prediction intervals are calibrated from out-of-fold validation residuals and are estimates rather than coverage guarantees.
- `scripts/run_benchmarks.py` uses the bundled `data/sample_sales.csv` plus synthetic monthly and hourly fixtures; external real-world benchmarks should record their source and license.

## Provenance

- Built on an authorized fork/extension of `weijiap/forecasting-platform` following the KairoLab specification in `plan.md`.
- Core dependencies: `pandas`, `numpy`, `scikit-learn`, `scipy`, `streamlit`, `plotly`, `fastapi`, `openpyxl`, `pyarrow` (see `pyproject.toml`).
