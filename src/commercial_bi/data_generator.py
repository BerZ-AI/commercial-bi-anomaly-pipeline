"""Realistic synthetic commercial dataset generator with controlled anomalies and data-quality defects."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from commercial_bi.config import PipelineConfig


@dataclass
class GeneratedDataset:
    """Container for generated commercial star-schema tables and generation metadata."""

    products: pd.DataFrame
    reps: pd.DataFrame
    targets: pd.DataFrame
    sales: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


class SyntheticCommercialGenerator:
    """Generates multi-dimensional B2B/B2C commercial sales, targets, and reference tables."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def generate(self) -> GeneratedDataset:
        """Generate products, reps, monthly targets, and daily sales transactions."""
        products = self._generate_products()
        reps = self._generate_reps()
        dates = pd.date_range(self.config.start_date, periods=self.config.periods_days, freq="D")
        targets = self._generate_targets(dates)
        sales, injected_anomalies = self._generate_sales(dates, products, reps)

        quality_defects = 0
        if self.config.inject_quality_issues:
            sales, quality_defects = self._inject_quality_defects(sales)

        return GeneratedDataset(
            products=products,
            reps=reps,
            targets=targets,
            sales=sales,
            metadata={
                "seed": self.config.seed,
                "periods_days": self.config.periods_days,
                "injected_anomaly_dates": injected_anomalies,
                "injected_quality_defects": quality_defects,
            },
        )

    def _generate_products(self) -> pd.DataFrame:
        n = self.config.n_products
        categories = self.rng.choice(self.config.categories, size=n)
        unit_prices = np.round(self.rng.uniform(80.0, 2400.0, size=n), 2)
        margin_ratios = self.rng.uniform(0.32, 0.72, size=n)
        unit_costs = np.round(unit_prices * (1.0 - margin_ratios), 2)

        return pd.DataFrame(
            {
                "product_id": [f"PRD-{i + 1:03d}" for i in range(n)],
                "product_name": [f"{cat} Suite {i + 1:02d}" for i, cat in enumerate(categories)],
                "category": categories,
                "unit_price": unit_prices,
                "unit_cost": unit_costs,
                "target_margin_pct": np.round(margin_ratios * 100, 2),
            }
        )

    def _generate_reps(self) -> pd.DataFrame:
        n = self.config.n_reps
        regions = [self.config.regions[i % len(self.config.regions)] for i in range(n)]
        tenures = self.rng.integers(4, 72, size=n)
        quotas = np.round(self.rng.uniform(35000.0, 95000.0, size=n), -2)

        return pd.DataFrame(
            {
                "rep_id": [f"REP-{i + 1:03d}" for i in range(n)],
                "rep_name": [f"Account Exec {i + 1:02d}" for i in range(n)],
                "region": regions,
                "tenure_months": tenures,
                "monthly_quota": quotas,
            }
        )

    def _generate_targets(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        months = sorted({d.strftime("%Y-%m") for d in dates})
        rows = []
        base_region_target = {"AMER": 260000.0, "EMEA": 210000.0, "APAC": 165000.0, "LATAM": 120000.0}
        for idx, month in enumerate(months):
            growth_factor = 1.0 + 0.008 * idx
            q4_boost = 1.15 if month.endswith(("-10", "-11", "-12")) else 1.0
            for region in self.config.regions:
                base = base_region_target.get(region, 150000.0)
                rows.append(
                    {
                        "month": month,
                        "region": region,
                        "revenue_target": round(base * growth_factor * q4_boost, 2),
                        "margin_target_pct": 48.0,
                    }
                )
        return pd.DataFrame(rows)

    def _generate_sales(
        self,
        dates: pd.DatetimeIndex,
        products: pd.DataFrame,
        reps: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[str]]:
        rows = []
        order_counter = 1
        injected_anomalies: list[str] = []

        # Choose deterministic anomaly windows inside the timeline if enabled
        anomaly_drop_day = dates[int(len(dates) * 0.45)].strftime("%Y-%m-%d")
        anomaly_spike_day = dates[int(len(dates) * 0.72)].strftime("%Y-%m-%d")
        anomaly_discount_day = dates[int(len(dates) * 0.85)].strftime("%Y-%m-%d")

        if self.config.inject_kpi_anomalies:
            injected_anomalies = [anomaly_drop_day, anomaly_spike_day, anomaly_discount_day]

        prod_records = products.to_dict("records")
        rep_records = reps.to_dict("records")

        for day_idx, dt in enumerate(dates):
            day_str = dt.strftime("%Y-%m-%d")
            # Trend + weekly seasonality + annual seasonality
            trend = 1.0 + 0.0007 * day_idx
            dow = dt.day_of_week
            weekly_factor = 1.18 if dow in (1, 2, 3) else (0.62 if dow >= 5 else 1.0)
            annual_factor = 1.0 + 0.18 * np.sin(2 * np.pi * dt.day_of_year / 365.25 - 1.2)

            expected_orders = 18 * trend * weekly_factor * annual_factor
            if self.config.inject_kpi_anomalies:
                if day_str == anomaly_drop_day:
                    expected_orders *= 0.22
                elif day_str == anomaly_spike_day:
                    expected_orders *= 2.85

            n_orders = max(1, int(self.rng.poisson(expected_orders)))
            for _ in range(n_orders):
                prod = prod_records[int(self.rng.integers(0, len(prod_records)))]
                rep = rep_records[int(self.rng.integers(0, len(rep_records)))]
                channel = str(self.rng.choice(self.config.channels, p=[0.35, 0.25, 0.22, 0.18]))
                qty = int(self.rng.integers(1, 9))
                discount_pct = float(np.round(self.rng.beta(1.5, 14.0) * 0.35, 4))

                if self.config.inject_kpi_anomalies and day_str == anomaly_discount_day:
                    discount_pct = float(np.round(self.rng.uniform(0.45, 0.65), 4))
                elif self.config.inject_kpi_anomalies and day_str == anomaly_spike_day:
                    qty = int(self.rng.integers(8, 22))

                unit_price = float(prod["unit_price"])
                unit_cost = float(prod["unit_cost"])
                gross_rev = round(qty * unit_price, 2)
                net_rev = round(gross_rev * (1.0 - discount_pct), 2)
                cogs = round(qty * unit_cost, 2)
                gross_margin = round(net_rev - cogs, 2)

                rows.append(
                    {
                        "order_id": f"ORD-{order_counter:06d}",
                        "order_date": day_str,
                        "product_id": prod["product_id"],
                        "rep_id": rep["rep_id"],
                        "region": rep["region"],
                        "channel": channel,
                        "quantity": qty,
                        "unit_price": unit_price,
                        "discount_pct": discount_pct,
                        "gross_revenue": gross_rev,
                        "net_revenue": net_rev,
                        "cogs": cogs,
                        "gross_margin": gross_margin,
                        "status": "Completed",
                    }
                )
                order_counter += 1

        return pd.DataFrame(rows), injected_anomalies

    def _inject_quality_defects(self, sales: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Inject controlled data-quality defects for the validation gate to catch and quarantine."""
        df = sales.copy()
        defects = 0
        if len(df) < 50:
            return df, defects

        # 1. Negative quantity
        df.loc[5, "quantity"] = -3
        defects += 1

        # 2. Invalid discount (> 1.0)
        df.loc[12, "discount_pct"] = 1.25
        defects += 1

        # 3. Missing rep_id
        df.loc[20, "rep_id"] = None
        defects += 1

        # 4. Orphan product_id (referential integrity error)
        df.loc[28, "product_id"] = "PRD-999"
        defects += 1

        # 5. Revenue arithmetic mismatch
        df.loc[35, "net_revenue"] = float(df.loc[35, "net_revenue"]) + 999.99
        defects += 1

        # 6. Duplicate order_id row
        dup_row = df.iloc[[40]].copy()
        df = pd.concat([df, dup_row], ignore_index=True)
        defects += 1

        return df, defects
