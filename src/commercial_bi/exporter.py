"""Power BI and Tableau-ready CSV star-schema and analytical mart exporter."""

from pathlib import Path

import pandas as pd


class BIExporter:
    """Exports dimensional tables, fact tables, and ML marts as UTF-8 CSVs for Power BI / Tableau."""

    def __init__(self, export_dir: Path | str) -> None:
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)

    def export_all(
        self,
        products: pd.DataFrame,
        reps: pd.DataFrame,
        targets: pd.DataFrame,
        clean_sales: pd.DataFrame,
        monthly_perf: pd.DataFrame,
        channel_mix: pd.DataFrame,
        anomalies: pd.DataFrame,
        forecast: pd.DataFrame,
        quality_report: pd.DataFrame,
    ) -> dict[str, Path]:
        """Write all BI-ready CSVs and return a mapping of table names to file paths."""
        dim_date = self._build_dim_date(forecast["date"])

        tables = {
            "dim_date": dim_date,
            "dim_products": products,
            "dim_reps": reps,
            "fact_targets": targets,
            "fact_sales": clean_sales,
            "mart_monthly_regional_performance": monthly_perf,
            "mart_channel_mix": channel_mix,
            "mart_kpi_anomalies": anomalies,
            "mart_sales_forecast": forecast,
            "data_quality_report": quality_report,
        }

        exported: dict[str, Path] = {}
        for name, df in tables.items():
            out_path = self.export_dir / f"{name}.csv"
            df.to_csv(out_path, index=False, encoding="utf-8")
            exported[name] = out_path
        return exported

    @staticmethod
    def _build_dim_date(dates: pd.Series) -> pd.DataFrame:
        dt = pd.to_datetime(dates).drop_duplicates().sort_values()
        return pd.DataFrame(
            {
                "date": dt.dt.strftime("%Y-%m-%d"),
                "year": dt.dt.year,
                "quarter": "Q" + dt.dt.quarter.astype(str),
                "year_month": dt.dt.strftime("%Y-%m"),
                "month_num": dt.dt.month,
                "month_name": dt.dt.strftime("%b"),
                "week_of_year": dt.dt.isocalendar().week.astype(int),
                "day_of_week": dt.dt.strftime("%a"),
                "is_weekend": dt.dt.day_of_week >= 5,
            }
        ).reset_index(drop=True)
