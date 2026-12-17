"""Tests for SQLite analytical warehouse and SQL KPI marts."""

from pathlib import Path

from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator
from commercial_bi.validation import DataQualityValidator
from commercial_bi.warehouse import CommercialWarehouse


def test_warehouse_loads_and_queries_marts(tmp_path: Path) -> None:
    cfg = PipelineConfig(periods_days=90, inject_quality_issues=True, seed=11)
    dataset = SyntheticCommercialGenerator(cfg).generate()
    report = DataQualityValidator().validate(dataset.sales, dataset.products, dataset.reps)

    db_path = tmp_path / "test_dw.sqlite"
    wh = CommercialWarehouse(db_path)
    wh.load_tables(
        products=dataset.products,
        reps=dataset.reps,
        targets=dataset.targets,
        clean_sales=report.clean_sales,
        quarantined_sales=report.quarantined_sales,
    )

    daily = wh.query_daily_kpis()
    monthly = wh.query_monthly_regional_performance()
    channels = wh.query_channel_mix()
    reps = wh.query_rep_leaderboard()

    assert db_path.exists()
    assert len(daily) == 90
    assert {"order_date", "net_revenue", "margin_pct", "avg_discount_pct"}.issubset(daily.columns)
    assert {"month", "region", "target_attainment_pct", "mom_growth_pct"}.issubset(monthly.columns)
    assert abs(channels["revenue_share_pct"].sum() - 100.0) < 0.2
    assert len(reps) == cfg.n_reps
