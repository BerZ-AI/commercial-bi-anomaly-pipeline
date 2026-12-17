"""Time-series sales forecasting with seasonal-trend Ridge regression and backtest evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


@dataclass
class ForecastResult:
    """Container for combined historical/forecast series and backtest accuracy metrics."""

    forecast_df: pd.DataFrame
    mae: float
    rmse: float
    mape_pct: float


class SalesForecaster:
    """Forecasts daily net revenue with weekly/annual Fourier seasonality and linear trend."""

    def __init__(self, horizon_days: int = 30, backtest_days: int = 30, alpha: float = 1.0) -> None:
        self.horizon_days = horizon_days
        self.backtest_days = backtest_days
        self.alpha = alpha

    def fit_predict(self, daily_kpis: pd.DataFrame) -> ForecastResult:
        """Backtest on a trailing holdout window, then fit on full history and forecast ahead."""
        if daily_kpis.empty:
            raise ValueError("Cannot forecast on an empty daily KPI dataset.")

        df = daily_kpis[["order_date", "net_revenue"]].copy()
        df["order_date"] = pd.to_datetime(df["order_date"])
        df = df.sort_values("order_date").reset_index(drop=True)

        # Ensure continuous daily index
        full_idx = pd.date_range(df["order_date"].min(), df["order_date"].max(), freq="D")
        df = df.set_index("order_date").reindex(full_idx).rename_axis("order_date").reset_index()
        df["net_revenue"] = df["net_revenue"].ffill().fillna(0.0)

        start_date = df["order_date"].min()
        X_all = self._build_features(df["order_date"], start_date)
        y_all = df["net_revenue"].to_numpy()

        # Backtest on trailing window if enough history exists
        bt_days = min(self.backtest_days, max(7, len(df) // 5))
        if len(df) > bt_days + 14:
            split = len(df) - bt_days
            bt_model = Ridge(alpha=self.alpha)
            bt_model.fit(X_all[:split], y_all[:split])
            bt_pred = np.maximum(0.0, bt_model.predict(X_all[split:]))
            mae, rmse, mape = self._compute_metrics(y_all[split:], bt_pred)
        else:
            mae, rmse, mape = 0.0, 0.0, 0.0

        # Final fit on full history
        model = Ridge(alpha=self.alpha)
        model.fit(X_all, y_all)
        fitted = np.maximum(0.0, model.predict(X_all))
        resid_std = float(np.std(y_all - fitted, ddof=1)) if len(y_all) > 2 else 0.0

        # Future dates
        last_date = df["order_date"].max()
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=self.horizon_days, freq="D")
        X_future = self._build_features(pd.Series(future_dates), start_date)
        future_pred = np.maximum(0.0, model.predict(X_future))

        # Slight uncertainty widening over the horizon
        horizon_steps = np.arange(1, self.horizon_days + 1)
        interval_width = 1.96 * resid_std * np.sqrt(1.0 + 0.015 * horizon_steps)

        hist_out = pd.DataFrame(
            {
                "date": df["order_date"].dt.strftime("%Y-%m-%d"),
                "record_type": "Historical",
                "actual_revenue": np.round(y_all, 2),
                "predicted_revenue": np.round(fitted, 2),
                "lower_95": np.round(np.maximum(0.0, fitted - 1.96 * resid_std), 2),
                "upper_95": np.round(fitted + 1.96 * resid_std, 2),
            }
        )

        fut_out = pd.DataFrame(
            {
                "date": future_dates.strftime("%Y-%m-%d"),
                "record_type": "Forecast",
                "actual_revenue": np.nan,
                "predicted_revenue": np.round(future_pred, 2),
                "lower_95": np.round(np.maximum(0.0, future_pred - interval_width), 2),
                "upper_95": np.round(future_pred + interval_width, 2),
            }
        )

        combined = pd.concat([hist_out, fut_out], ignore_index=True)
        return ForecastResult(
            forecast_df=combined,
            mae=round(mae, 2),
            rmse=round(rmse, 2),
            mape_pct=round(mape, 2),
        )

    @staticmethod
    def _build_features(dates: pd.Series, start_date: pd.Timestamp) -> np.ndarray:
        t = (dates - start_date).dt.days.to_numpy(dtype=float)
        dow = dates.dt.day_of_week.to_numpy(dtype=float)
        doy = dates.dt.day_of_year.to_numpy(dtype=float)

        features = [
            t,
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(4.0 * np.pi * dow / 7.0),
            np.cos(4.0 * np.pi * dow / 7.0),
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(4.0 * np.pi * doy / 365.25),
            np.cos(4.0 * np.pi * doy / 365.25),
        ]
        return np.column_stack(features)

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
        err = y_true - y_pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        non_zero = y_true != 0
        mape = float(np.mean(np.abs(err[non_zero] / y_true[non_zero])) * 100.0) if np.any(non_zero) else 0.0
        return mae, rmse, mape
