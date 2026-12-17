"""Tests for data quality and schema validation."""

import pytest

from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator
from commercial_bi.validation import DataQualityValidator


def test_validator_catches_injected_defects() -> None:
    cfg = PipelineConfig(periods_days=60, inject_quality_issues=True, seed=42)
    dataset = SyntheticCommercialGenerator(cfg).generate()

    report = DataQualityValidator().validate(dataset.sales, dataset.products, dataset.reps)

    assert report.quarantined_records == 6
    assert report.clean_records == report.total_records - 6
    assert 0.0 < report.quality_score_pct < 100.0
    reason_tokens = {
        token
        for entry in report.quarantined_sales["quarantine_reason"]
        for token in str(entry).split(";")
    }
    assert reason_tokens.issuperset(
        {
            "positive_quantity",
            "valid_discount_range",
            "null_critical_fields",
            "referential_integrity_product",
            "revenue_arithmetic_consistency",
            "duplicate_order_id",
        }
    )


def test_validator_clean_dataset_scores_100_percent() -> None:
    cfg = PipelineConfig(periods_days=45, inject_quality_issues=False, seed=9)
    dataset = SyntheticCommercialGenerator(cfg).generate()

    report = DataQualityValidator().validate(dataset.sales, dataset.products, dataset.reps)

    assert report.quarantined_records == 0
    assert report.quality_score_pct == 100.0


def test_validator_raises_on_missing_schema_columns() -> None:
    cfg = PipelineConfig(periods_days=30, inject_quality_issues=False)
    dataset = SyntheticCommercialGenerator(cfg).generate()
    broken_sales = dataset.sales.drop(columns=["net_revenue"])

    with pytest.raises(ValueError, match="missing required columns"):
        DataQualityValidator().validate(broken_sales, dataset.products, dataset.reps)
