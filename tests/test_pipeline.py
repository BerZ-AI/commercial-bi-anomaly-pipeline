"""End-to-end integration tests for the Commercial BI pipeline."""

from pathlib import Path

from commercial_bi.config import PipelineConfig
from commercial_bi.pipeline import main, run_pipeline


def test_end_to_end_pipeline_creates_db_and_bi_exports(tmp_path: Path) -> None:
    cfg = PipelineConfig(output_dir=tmp_path, periods_days=120, forecast_horizon_days=14, seed=42)
    result = run_pipeline(cfg)

    assert cfg.resolve_paths().db_path.exists()
    assert len(result.exported_files) == 10
    for path in result.exported_files.values():
        assert path.exists()
        assert path.stat().st_size > 0

    assert result.validation.quarantined_records == 6
    assert result.anomaly_count >= 1


def test_cli_entrypoint_returns_zero(tmp_path: Path) -> None:
    exit_code = main(["--output-dir", str(tmp_path), "--days", "90", "--horizon", "14", "--seed", "7"])
    assert exit_code == 0
    assert (tmp_path / "bi_exports" / "mart_sales_forecast.csv").exists()
