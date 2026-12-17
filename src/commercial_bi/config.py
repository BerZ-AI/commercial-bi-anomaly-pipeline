"""Configuration settings for the Commercial BI pipeline."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Centralized configuration for dataset generation, validation, ML, and BI export."""

    output_dir: Path = Path("outputs")
    db_path: Path = Path("outputs/commercial_dw.sqlite")
    bi_export_dir: Path = Path("outputs/bi_exports")
    seed: int = 42
    start_date: str = "2024-01-01"
    periods_days: int = 540
    n_products: int = 24
    n_reps: int = 16
    inject_quality_issues: bool = True
    inject_kpi_anomalies: bool = True
    zscore_threshold: float = 2.5
    isolation_contamination: float = 0.04
    forecast_horizon_days: int = 30
    backtest_days: int = 30
    regions: tuple[str, ...] = ("AMER", "EMEA", "APAC", "LATAM")
    channels: tuple[str, ...] = ("Direct", "Partner", "E-Commerce", "Enterprise")
    categories: tuple[str, ...] = ("Cloud", "Analytics", "Security", "Services")

    def resolve_paths(self) -> "PipelineConfig":
        """Return a copy with output subdirectories normalized under output_dir."""
        base = Path(self.output_dir)
        db = Path(self.db_path) if self.db_path != Path("outputs/commercial_dw.sqlite") else base / "commercial_dw.sqlite"
        bi = Path(self.bi_export_dir) if self.bi_export_dir != Path("outputs/bi_exports") else base / "bi_exports"
        return PipelineConfig(
            output_dir=base,
            db_path=db,
            bi_export_dir=bi,
            seed=self.seed,
            start_date=self.start_date,
            periods_days=self.periods_days,
            n_products=self.n_products,
            n_reps=self.n_reps,
            inject_quality_issues=self.inject_quality_issues,
            inject_kpi_anomalies=self.inject_kpi_anomalies,
            zscore_threshold=self.zscore_threshold,
            isolation_contamination=self.isolation_contamination,
            forecast_horizon_days=self.forecast_horizon_days,
            backtest_days=self.backtest_days,
            regions=self.regions,
            channels=self.channels,
            categories=self.categories,
        )
