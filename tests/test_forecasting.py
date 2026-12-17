"""Tests for time-series sales forecasting."""

from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator
from commercial_bi.validation import DataQualityValidator
from commercial_bi.warehouse import CommercialWarehouse
from commercial_bi.forecasting import SalesForecaster


def test_forecaster_produces_horizon_and_backtest_metrics(tmp_path) -> None:
    cfg = PipelineConfig(periods_days=180, inject_quality_issues=False, seed=42)
    dataset = SyntheticCommercialGenerator(cfg).generate()
    report = DataQualityValidator().validate(dataset.sales, dataset.products, dataset.reps)

    wh = CommercialWarehouse(tmp_path / "fc.sqlite")
    wh.load_tables(dataset.products, dataset.reps, dataset.targets, report.clean_sales)
    daily = wh.query_daily_kpis()

    res = SalesForecaster(horizon_days=30, backtest_days=30).fit_predict(daily)
    fut = res.forecast_df[res.forecast_df["record_type"] == "Forecast"]
    hist = res.forecast_df[res.forecast_df["record_type"] == "Historical"]

    assert len(hist) == len(daily)
    assert len(fut) == 30
    assert (fut["predicted_revenue"] >= 0.0).all()
    assert (fut["upper_95"] >= fut["predicted_revenue"]).all()
    assert (fut["lower_95"] <= fut["predicted_revenue"]).all()
    assert res.mae > 0.0
    assert res.rmse >= res.mae
    assert res.mape_pct >= 0.0
