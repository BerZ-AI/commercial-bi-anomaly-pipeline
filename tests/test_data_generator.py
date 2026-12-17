"""Tests for the synthetic commercial dataset generator."""

from commercial_bi.config import PipelineConfig
from commercial_bi.data_generator import SyntheticCommercialGenerator


def test_generator_produces_expected_tables_and_counts() -> None:
    cfg = PipelineConfig(periods_days=90, n_products=10, n_reps=8, seed=123)
    dataset = SyntheticCommercialGenerator(cfg).generate()

    assert len(dataset.products) == 10
    assert len(dataset.reps) == 8
    assert not dataset.targets.empty
    assert not dataset.sales.empty
    assert dataset.metadata["injected_quality_defects"] == 6
    assert len(dataset.metadata["injected_anomaly_dates"]) == 3


def test_generator_is_reproducible_with_same_seed() -> None:
    cfg = PipelineConfig(periods_days=60, seed=77)
    d1 = SyntheticCommercialGenerator(cfg).generate()
    d2 = SyntheticCommercialGenerator(cfg).generate()

    assert d1.sales.equals(d2.sales)
    assert d1.products.equals(d2.products)
