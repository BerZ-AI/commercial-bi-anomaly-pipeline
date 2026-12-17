"""Tests for KPI anomaly detection."""

from commercial_bi.anomaly_detection import KPIAnomalyDetector
from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator
from commercial_bi.validation import DataQualityValidator
from commercial_bi.warehouse import CommercialWarehouse


def test_anomaly_detector_flags_injected_anomalies(tmp_path) -> None:
    cfg = PipelineConfig(periods_days=180, inject_quality_issues=False, inject_kpi_anomalies=True, seed=42)
    dataset = SyntheticCommercialGenerator(cfg).generate()
    report = DataQualityValidator().validate(dataset.sales, dataset.products, dataset.reps)

    wh = CommercialWarehouse(tmp_path / "anom.sqlite")
    wh.load_tables(dataset.products, dataset.reps, dataset.targets, report.clean_sales)
    daily = wh.query_daily_kpis()

    result = KPIAnomalyDetector(zscore_threshold=2.3, contamination=0.04).detect(daily)
    flagged_dates = set(result.loc[result["is_anomaly"], "order_date"])
    injected_dates = set(dataset.metadata["injected_anomaly_dates"])

    # At least 2 of the 3 injected anomalies should be clearly flagged
    assert len(flagged_dates.intersection(injected_dates)) >= 2
    assert {"anomaly_type", "severity", "iforest_anomaly_score"}.issubset(result.columns)
