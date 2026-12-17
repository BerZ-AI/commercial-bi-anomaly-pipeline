"""End-to-end orchestration and CLI for the Commercial BI Anomaly & Forecasting pipeline."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from commercial_bi.anomaly_detection import KPIAnomalyDetector
from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator
from commercial_bi.exporter import BIExporter
from commercial_bi.forecasting import ForecastResult, SalesForecaster
from commercial_bi.validation import DataQualityValidator, ValidationReport
from commercial_bi.warehouse import CommercialWarehouse


@dataclass
class PipelineResult:
    """Summary of all artifacts and metrics produced by a pipeline run."""

    config: PipelineConfig
    validation: ValidationReport
    anomaly_count: int
    forecast: ForecastResult
    exported_files: dict[str, Path]


def run_pipeline(config: PipelineConfig | None = None) -> PipelineResult:
    """Execute data generation, validation, SQLite warehousing, ML, and BI export."""
    cfg = (config or PipelineConfig()).resolve_paths()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic data generation
    dataset = SyntheticCommercialGenerator(cfg).generate()

    # 2. Data quality & schema validation
    validation = DataQualityValidator().validate(
        sales=dataset.sales,
        products=dataset.products,
        reps=dataset.reps,
    )

    # 3. SQLite analytical warehouse & SQL KPI marts
    warehouse = CommercialWarehouse(cfg.db_path)
    warehouse.load_tables(
        products=dataset.products,
        reps=dataset.reps,
        targets=dataset.targets,
        clean_sales=validation.clean_sales,
        quarantined_sales=validation.quarantined_sales,
    )
    daily_kpis = warehouse.query_daily_kpis()
    monthly_perf = warehouse.query_monthly_regional_performance()
    channel_mix = warehouse.query_channel_mix()

    # 4. KPI anomaly detection
    anomalies_df = KPIAnomalyDetector(
        zscore_threshold=cfg.zscore_threshold,
        contamination=cfg.isolation_contamination,
        random_state=cfg.seed,
    ).detect(daily_kpis)
    anomaly_count = int(anomalies_df["is_anomaly"].sum())

    # 5. Time-series sales forecasting
    forecast_result = SalesForecaster(
        horizon_days=cfg.forecast_horizon_days,
        backtest_days=cfg.backtest_days,
    ).fit_predict(daily_kpis)

    # 6. Power BI / Tableau CSV export
    exported = BIExporter(cfg.bi_export_dir).export_all(
        products=dataset.products,
        reps=dataset.reps,
        targets=dataset.targets,
        clean_sales=validation.clean_sales,
        monthly_perf=monthly_perf,
        channel_mix=channel_mix,
        anomalies=anomalies_df,
        forecast=forecast_result.forecast_df,
        quality_report=validation.to_dataframe(),
    )

    return PipelineResult(
        config=cfg,
        validation=validation,
        anomaly_count=anomaly_count,
        forecast=forecast_result,
        exported_files=exported,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running the commercial BI pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Commercial Control, Data Quality, Anomaly Detection & Forecasting pipeline."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for SQLite DB and BI CSVs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic generation.")
    parser.add_argument("--days", type=int, default=540, help="Number of historical days to simulate.")
    parser.add_argument("--horizon", type=int, default=30, help="Forecast horizon in days.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(
        output_dir=args.output_dir,
        seed=args.seed,
        periods_days=args.days,
        forecast_horizon_days=args.horizon,
    )
    result = run_pipeline(cfg)

    print(f"Quality Score     : {result.validation.quality_score_pct:.2f}% ({result.validation.clean_records}/{result.validation.total_records} clean)")
    print(f"Quarantined Rows  : {result.validation.quarantined_records}")
    print(f"Anomalies Flagged : {result.anomaly_count}")
    print(f"Forecast Backtest : MAE={result.forecast.mae:.2f} | RMSE={result.forecast.rmse:.2f} | MAPE={result.forecast.mape_pct:.2f}%")
    print(f"SQLite Warehouse  : {result.config.db_path}")
    print(f"BI CSV Exports    : {len(result.exported_files)} files written to {result.config.bi_export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
