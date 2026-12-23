"""Model registry and unified fit(history)/forecast(horizon) adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

from forecasting_platform.features import (
    FeatureSpec,
    build_next_step_features,
    create_features_with_spec,
    lag_column_name,
)
from forecasting_platform.training.trainer import TrainerConfig, train_random_forest

SEASON_LENGTH = 7


# ---------------------------------------------------------------------------
# New KairoLab unified fit(history) / forecast(horizon) adapter contract
# ---------------------------------------------------------------------------


class ForecastAdapter(Protocol):
    """Unified adapter contract for baseline, statistical, and ML models."""

    model_id: str
    complexity_rank: int

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]: ...

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None: ...

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray: ...

    def clone(self) -> ForecastAdapter: ...


def _apply_nonnegative(preds: np.ndarray, nonnegative: bool) -> np.ndarray:
    if nonnegative:
        return np.maximum(preds, 0.0)
    return preds


@dataclass
class NaiveAdapter:
    """Repeat the last observed value for all horizon steps."""

    model_id: str = "naive"
    complexity_rank: int = 1
    _last_value: float = field(default=0.0, init=False, repr=False)

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]:
        if history_len < 1:
            return False, "Requires at least 1 observation."
        return True, None

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None:
        self._last_value = float(history["y"].iloc[-1])

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray:
        preds = np.full(horizon, self._last_value, dtype=float)
        return _apply_nonnegative(preds, nonnegative)

    def clone(self) -> NaiveAdapter:
        return NaiveAdapter(
            model_id=self.model_id, complexity_rank=self.complexity_rank
        )


@dataclass
class SeasonalNaiveAdapter:
    """Repeat the last complete seasonal cycle."""

    model_id: str = "seasonal_naive"
    complexity_rank: int = 2
    _season_values: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=float), init=False, repr=False
    )

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]:
        if seasonal_period is None or seasonal_period <= 1:
            return False, "No confirmed seasonal period (> 1) available."
        if history_len < seasonal_period:
            return (
                False,
                f"Requires at least {seasonal_period} observations; got {history_len}.",
            )
        return True, None

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None:
        if seasonal_period is None or seasonal_period <= 1:
            raise ValueError("seasonal_naive requires seasonal_period > 1.")
        self._season_values = history["y"].iloc[-seasonal_period:].to_numpy(dtype=float)

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray:
        m = len(self._season_values)
        idx = np.arange(horizon) % m
        preds = self._season_values[idx].astype(float)
        return _apply_nonnegative(preds, nonnegative)

    def clone(self) -> SeasonalNaiveAdapter:
        return SeasonalNaiveAdapter(
            model_id=self.model_id, complexity_rank=self.complexity_rank
        )


@dataclass
class DriftAdapter:
    """Linear extrapolation through the first and last historical observations."""

    model_id: str = "drift"
    complexity_rank: int = 3
    _last_value: float = field(default=0.0, init=False, repr=False)
    _slope: float = field(default=0.0, init=False, repr=False)

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]:
        if history_len < 2:
            return False, "Requires at least 2 observations."
        return True, None

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None:
        y = history["y"].to_numpy(dtype=float)
        self._last_value = float(y[-1])
        self._slope = float((y[-1] - y[0]) / (len(y) - 1))

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray:
        steps = np.arange(1, horizon + 1, dtype=float)
        preds = self._last_value + steps * self._slope
        return _apply_nonnegative(preds, nonnegative)

    def clone(self) -> DriftAdapter:
        return DriftAdapter(
            model_id=self.model_id, complexity_rank=self.complexity_rank
        )


@dataclass
class ETSAdapter:
    """Exponential Smoothing (SES / Holt damped trend / additive Holt-Winters).

    Implemented with NumPy/SciPy L-BFGS-B optimization so it has no external
    dependency on statsmodels while supporting level, damped trend, and additive
    seasonality across arbitrary numeric targets (including non-positive values).
    """

    model_id: str = "ets"
    complexity_rank: int = 4
    _level: float = field(default=0.0, init=False, repr=False)
    _trend: float = field(default=0.0, init=False, repr=False)
    _phi: float = field(default=1.0, init=False, repr=False)
    _seasonals: np.ndarray | None = field(default=None, init=False, repr=False)
    _mode: str = field(default="ses", init=False, repr=False)

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]:
        if history_len < 6:
            return False, f"Requires at least 6 observations; got {history_len}."
        return True, None

    @staticmethod
    def _simulate_holt_damped(
        y: np.ndarray, alpha: float, beta: float, phi: float
    ) -> tuple[float, float, float]:
        level = float(y[0])
        trend = float(y[1] - y[0]) if len(y) > 1 else 0.0
        sse = 0.0
        for val in y[1:]:
            pred = level + phi * trend
            err = val - pred
            sse += err * err
            prev_level = level
            level = alpha * val + (1.0 - alpha) * (level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * (phi * trend)
        return sse, level, trend

    @staticmethod
    def _simulate_hw_additive(
        y: np.ndarray, m: int, alpha: float, beta: float, gamma: float, phi: float
    ) -> tuple[float, float, float, np.ndarray]:
        seasonals = (y[:m] - np.mean(y[:m])).copy()
        level = float(np.mean(y[:m]))
        trend = float((np.mean(y[m : 2 * m]) - np.mean(y[:m])) / m)
        sse = 0.0
        for t in range(m, len(y)):
            s_idx = t % m
            pred = level + phi * trend + seasonals[s_idx]
            err = y[t] - pred
            sse += err * err
            prev_level = level
            level = alpha * (y[t] - seasonals[s_idx]) + (1.0 - alpha) * (
                level + phi * trend
            )
            trend = beta * (level - prev_level) + (1.0 - beta) * (phi * trend)
            seasonals[s_idx] = gamma * (y[t] - level) + (1.0 - gamma) * seasonals[s_idx]
        # Reorder seasonals so index 0 corresponds to the next step after len(y)-1
        next_start = len(y) % m
        ordered_seasonals = np.concatenate(
            [seasonals[next_start:], seasonals[:next_start]]
        )
        return sse, level, trend, ordered_seasonals

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None:
        y = history["y"].to_numpy(dtype=float)
        n = len(y)

        if (
            seasonal_period is not None
            and seasonal_period > 1
            and n >= 2 * seasonal_period
        ):
            self._mode = "hw_add"
            m = seasonal_period

            def loss(params: np.ndarray) -> float:
                sse, _, _, _ = self._simulate_hw_additive(
                    y, m, params[0], params[1], params[2], params[3]
                )
                return sse

            res = minimize(
                loss,
                x0=np.array([0.3, 0.05, 0.2, 0.95]),
                bounds=[(0.01, 0.99), (0.0, 0.5), (0.01, 0.99), (0.8, 1.0)],
                method="L-BFGS-B",
            )
            a, b, g, p = res.x
            _, self._level, self._trend, self._seasonals = self._simulate_hw_additive(
                y, m, float(a), float(b), float(g), float(p)
            )
            self._phi = float(p)
        else:
            self._mode = "holt_damped"
            self._seasonals = None

            def loss_holt(params: np.ndarray) -> float:
                sse, _, _ = self._simulate_holt_damped(
                    y, params[0], params[1], params[2]
                )
                return sse

            res = minimize(
                loss_holt,
                x0=np.array([0.3, 0.05, 0.95]),
                bounds=[(0.01, 0.99), (0.0, 0.5), (0.8, 1.0)],
                method="L-BFGS-B",
            )
            a, b, p = res.x
            _, self._level, self._trend = self._simulate_holt_damped(
                y, float(a), float(b), float(p)
            )
            self._phi = float(p)

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray:
        preds = np.empty(horizon, dtype=float)
        phi_sum = 0.0
        for h in range(1, horizon + 1):
            phi_sum += self._phi**h
            val = self._level + phi_sum * self._trend
            if self._mode == "hw_add" and self._seasonals is not None:
                val += self._seasonals[(h - 1) % len(self._seasonals)]
            preds[h - 1] = val
        return _apply_nonnegative(preds, nonnegative)

    def clone(self) -> ETSAdapter:
        return ETSAdapter(model_id=self.model_id, complexity_rank=self.complexity_rank)


@dataclass
class RecursiveRFAdapter:
    """Random Forest adapter that builds causal features and forecasts recursively."""

    model_id: str = "random_forest"
    complexity_rank: int = 5
    differenced: bool = False
    n_estimators: int = 100
    max_depth: int | None = 10
    _model: RandomForestRegressor | None = field(default=None, init=False, repr=False)
    _feature_columns: list[str] = field(default_factory=list, init=False, repr=False)
    _history_values: list[float] = field(default_factory=list, init=False, repr=False)
    _target_col: str = field(default="y", init=False, repr=False)

    def check_eligibility(
        self,
        history_len: int,
        seasonal_period: int | None,
        feature_spec: FeatureSpec,
    ) -> tuple[bool, str | None]:
        min_required = feature_spec.warmup_rows + 10
        if history_len < min_required:
            return (
                False,
                f"Requires at least {min_required} observations after feature warmup; "
                f"got {history_len}.",
            )
        return True, None

    def fit(
        self,
        history: pd.DataFrame,
        feature_spec: FeatureSpec,
        seasonal_period: int | None,
        seed: int = 42,
    ) -> None:
        feat_df = create_features_with_spec(
            history[["ds", "y"]],
            target_column="y",
            timestamp_column="ds",
            spec=feature_spec,
        ).dropna()

        if feat_df.empty:
            raise ValueError("No training rows remain after causal feature warmup.")

        self._feature_columns = [
            c for c in feat_df.columns if c not in ("ds", "y", "observed")
        ]
        X = feat_df[self._feature_columns]
        y_target = feat_df["y"]
        if self.differenced:
            lag1_col = lag_column_name("y", 1)
            y_target = y_target - X[lag1_col]

        model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=seed,
            n_jobs=1,
        )
        model.fit(X, y_target)
        self._model = model
        self._history_values = history["y"].astype(float).tolist()

    def forecast(
        self,
        horizon: int,
        future_timestamps: pd.DatetimeIndex,
        feature_spec: FeatureSpec,
        nonnegative: bool = False,
    ) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(
                f"Model '{self.model_id}' must be fitted before forecasting."
            )

        working_history = list(self._history_values)
        preds = np.empty(horizon, dtype=float)
        lag1_col = lag_column_name("y", 1)

        for idx, ts in enumerate(future_timestamps):
            row_df = build_next_step_features(
                working_history,
                next_timestamp=pd.Timestamp(ts),
                target_column="y",
                spec=feature_spec,
            )[self._feature_columns]
            raw_pred = float(self._model.predict(row_df)[0])
            if self.differenced:
                value = raw_pred + float(row_df[lag1_col].iloc[0])
            else:
                value = raw_pred
            if nonnegative:
                value = max(value, 0.0)
            preds[idx] = value
            working_history.append(value)

        return preds

    def clone(self) -> RecursiveRFAdapter:
        return RecursiveRFAdapter(
            model_id=self.model_id,
            complexity_rank=self.complexity_rank,
            differenced=self.differenced,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
        )


def build_model_registry(
    candidate_models: tuple[str, ...] | None = None,
) -> list[ForecastAdapter]:
    """Return ordered candidate model adapters."""
    all_adapters: list[ForecastAdapter] = [
        NaiveAdapter(),
        SeasonalNaiveAdapter(),
        DriftAdapter(),
        ETSAdapter(),
        RecursiveRFAdapter(
            model_id="random_forest", complexity_rank=5, differenced=False
        ),
        RecursiveRFAdapter(
            model_id="random_forest_differenced", complexity_rank=6, differenced=True
        ),
    ]
    if candidate_models is None:
        return all_adapters
    wanted = set(candidate_models)
    return [adapter for adapter in all_adapters if adapter.model_id in wanted]


# ---------------------------------------------------------------------------
# Legacy Forecaster protocol & classes preserved for backward compatibility
# ---------------------------------------------------------------------------


class Forecaster(Protocol):
    """Interface shared by legacy baseline and machine-learning forecasters."""

    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    def predict(self, X: pd.DataFrame) -> pd.Series: ...


@dataclass
class LagForecaster:
    """Predict the value observed a fixed number of periods earlier."""

    name: str
    lag_column: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.lag_column not in X.columns:
            raise ValueError(f"Feature '{self.lag_column}' is required.")

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(
            X[self.lag_column].to_numpy(dtype=float),
            index=X.index,
            name="prediction",
        )


@dataclass
class RandomForestForecaster:
    """Legacy Random Forest wrapper."""

    name: str
    config: TrainerConfig = field(default_factory=TrainerConfig)
    difference_from: str | None = None
    _model: Any = field(default=None, init=False, repr=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        target = y - X[self.difference_from] if self.difference_from else y
        self._model = train_random_forest(X, target, self.config).model

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self._model is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before predicting.")

        predictions = pd.Series(
            self._model.predict(X),
            index=X.index,
            name="prediction",
        )

        if self.difference_from:
            predictions = predictions + X[self.difference_from].astype(float)

        return predictions.rename("prediction")


def build_default_forecasters(
    target_column: str,
    config: TrainerConfig | None = None,
) -> list[Forecaster]:
    """Return the legacy candidate models."""
    trainer_config = config or TrainerConfig()
    last_value = lag_column_name(target_column, 1)

    return [
        LagForecaster(name="naive", lag_column=last_value),
        LagForecaster(
            name="seasonal_naive",
            lag_column=lag_column_name(target_column, SEASON_LENGTH),
        ),
        RandomForestForecaster(name="random_forest", config=trainer_config),
        RandomForestForecaster(
            name="random_forest_differenced",
            config=trainer_config,
            difference_from=last_value,
        ),
    ]
