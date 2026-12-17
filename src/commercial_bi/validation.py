"""Schema and business-consistency validation for commercial datasets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


REQUIRED_SALES_COLUMNS = (
    "order_id",
    "order_date",
    "product_id",
    "rep_id",
    "region",
    "channel",
    "quantity",
    "unit_price",
    "discount_pct",
    "gross_revenue",
    "net_revenue",
    "cogs",
    "gross_margin",
    "status",
)

REQUIRED_PRODUCT_COLUMNS = (
    "product_id",
    "product_name",
    "category",
    "unit_price",
    "unit_cost",
    "target_margin_pct",
)

REQUIRED_REP_COLUMNS = (
    "rep_id",
    "rep_name",
    "region",
    "tenure_months",
    "monthly_quota",
)


@dataclass
class ValidationCheckResult:
    """Result of an individual data-quality validation rule."""

    check_name: str
    passed: bool
    failed_count: int
    severity: str
    details: str


@dataclass
class ValidationReport:
    """Full validation output containing clean data, quarantined rows, and quality metrics."""

    clean_sales: pd.DataFrame
    quarantined_sales: pd.DataFrame
    checks: list[ValidationCheckResult]
    total_records: int
    clean_records: int
    quarantined_records: int
    quality_score_pct: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert check results into a tabular report for BI consumption."""
        return pd.DataFrame(
            [
                {
                    "check_name": c.check_name,
                    "status": "PASS" if c.passed else "FAIL",
                    "failed_count": c.failed_count,
                    "severity": c.severity,
                    "details": c.details,
                    "total_records": self.total_records,
                    "quality_score_pct": self.quality_score_pct,
                }
                for c in self.checks
            ]
        )


class DataQualityValidator:
    """Validates schema completeness, domain constraints, arithmetic consistency, and referential integrity."""

    def validate(
        self,
        sales: pd.DataFrame,
        products: pd.DataFrame,
        reps: pd.DataFrame,
    ) -> ValidationReport:
        """Run all validation rules and split records into clean and quarantined sets."""
        self._assert_required_columns(sales, REQUIRED_SALES_COLUMNS, "fact_sales")
        self._assert_required_columns(products, REQUIRED_PRODUCT_COLUMNS, "dim_products")
        self._assert_required_columns(reps, REQUIRED_REP_COLUMNS, "dim_reps")

        df = sales.copy()
        df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

        reasons = pd.Series("", index=df.index, dtype="object")
        checks: list[ValidationCheckResult] = []

        def apply_rule(name: str, invalid_mask: pd.Series, severity: str, details: str) -> None:
            nonlocal reasons
            count = int(invalid_mask.sum())
            checks.append(
                ValidationCheckResult(
                    check_name=name,
                    passed=count == 0,
                    failed_count=count,
                    severity=severity,
                    details=details,
                )
            )
            if count > 0:
                reasons = np.where(
                    invalid_mask,
                    np.where(reasons == "", name, reasons + ";" + name),
                    reasons,
                )
                reasons = pd.Series(reasons, index=df.index, dtype="object")

        # 1. Null checks on critical columns
        null_mask = df[["order_id", "order_date", "product_id", "rep_id", "region", "quantity", "net_revenue"]].isna().any(axis=1)
        apply_rule("null_critical_fields", null_mask, "HIGH", "Missing required key or metric value")

        # 2. Duplicate order_id
        dup_mask = df["order_id"].duplicated(keep="first") & df["order_id"].notna()
        apply_rule("duplicate_order_id", dup_mask, "HIGH", "Duplicate order_id detected")

        # 3. Positive quantity & unit price
        qty_mask = df["quantity"].fillna(0) <= 0
        apply_rule("positive_quantity", qty_mask, "HIGH", "Quantity must be strictly positive")

        # 4. Valid discount range [0, 1]
        disc_mask = (df["discount_pct"].fillna(-1) < 0.0) | (df["discount_pct"].fillna(2) > 1.0)
        apply_rule("valid_discount_range", disc_mask, "MEDIUM", "Discount percentage must be between 0 and 1")

        # 5. Referential integrity: product_id & rep_id
        valid_products = set(products["product_id"].dropna())
        orphan_prod_mask = ~df["product_id"].isin(valid_products)
        apply_rule("referential_integrity_product", orphan_prod_mask, "HIGH", "product_id missing from dim_products")

        valid_reps = set(reps["rep_id"].dropna())
        orphan_rep_mask = ~df["rep_id"].isin(valid_reps)
        apply_rule("referential_integrity_rep", orphan_rep_mask, "HIGH", "rep_id missing from dim_reps")

        # 6. Revenue arithmetic consistency
        expected_net = (df["gross_revenue"] * (1.0 - df["discount_pct"])).round(2)
        rev_mismatch_mask = (df["net_revenue"] - expected_net).abs() > 0.05
        apply_rule("revenue_arithmetic_consistency", rev_mismatch_mask, "MEDIUM", "net_revenue deviates from gross_revenue * (1 - discount_pct)")

        quarantine_mask = reasons != ""
        quarantined = df.loc[quarantine_mask].copy()
        quarantined["quarantine_reason"] = reasons.loc[quarantine_mask].values

        clean = df.loc[~quarantine_mask].copy()
        clean["order_date"] = clean["order_date"].dt.strftime("%Y-%m-%d")

        total = len(df)
        clean_count = len(clean)
        quarantined_count = len(quarantined)
        score = round((clean_count / total) * 100.0, 2) if total > 0 else 100.0

        return ValidationReport(
            clean_sales=clean.reset_index(drop=True),
            quarantined_sales=quarantined.reset_index(drop=True),
            checks=checks,
            total_records=total,
            clean_records=clean_count,
            quarantined_records=quarantined_count,
            quality_score_pct=score,
        )

    @staticmethod
    def _assert_required_columns(df: pd.DataFrame, required: tuple[str, ...], table_name: str) -> None:
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Table '{table_name}' is missing required columns: {missing}")
