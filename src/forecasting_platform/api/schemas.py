from pydantic import BaseModel, Field

MAX_HORIZON = 365


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str
    version: str


class ForecastRequest(BaseModel):
    """Time-series data submitted for forecasting."""

    timestamps: list[str]
    values: list[float]
    timestamp_column: str = "date"
    target_column: str = "value"
    horizon: int = Field(
        default=14,
        ge=1,
        le=MAX_HORIZON,
        description="Number of future periods to forecast.",
    )


class ModelScore(BaseModel):
    """Walk-forward and holdout accuracy for one candidate model."""

    model: str
    backtest_rmse: float
    backtest_mae: float
    holdout_rmse: float
    holdout_mae: float


class ForecastPoint(BaseModel):
    """One forecast beyond the last observation."""

    timestamp: str
    forecast: float


class ForecastSummaryResponse(BaseModel):
    """Forecast summary."""

    model: str
    rmse: float
    mae: float
    forecast_rows: int
    benchmarks: list[ModelScore]
    future_forecast: list[ForecastPoint]


class ForecastUploadResponse(ForecastSummaryResponse):
    """Forecast result returned after uploading a CSV file."""

    forecast: list[dict[str, str | float]]


class KairoLabRequest(BaseModel):
    """KairoLab fixed-origin forecasting request."""

    timestamps: list[str]
    values: list[float]
    timestamp_column: str = "ds"
    target_column: str = "y"
    horizon: int = Field(default=14, ge=1, le=MAX_HORIZON)
    folds: int = Field(default=3, ge=1, le=10)
    duplicate_policy: str = "reject"
    missing_policy: str = "reject"
    max_fill_gap: int = Field(default=3, ge=1, le=30)
    nonnegative_target: bool = False
    interval_level: float | None = Field(default=0.80, gt=0.0, lt=1.0)


class KairoLabForecastPoint(BaseModel):
    """Future forecast point with ISO-8601 timestamp precision and optional bounds."""

    ds: str
    horizon_step: int
    prediction: float
    lower: float | None = None
    upper: float | None = None


class KairoLabResponse(BaseModel):
    """Structured KairoLab response with audit, validation, holdout, and future forecast."""

    run_id: str
    dataset_fingerprint: str
    frequency: str
    selected_model: str
    validation_scores: list[dict[str, object]]
    holdout_metrics: list[dict[str, object]]
    interval_summary: dict[str, object] | None
    future_predictions: list[KairoLabForecastPoint]
