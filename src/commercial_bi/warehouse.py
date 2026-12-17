"""SQLite analytical data warehouse and SQL KPI mart queries."""

from pathlib import Path
import sqlite3

import pandas as pd


class CommercialWarehouse:
    """Manages SQLite persistence and SQL-based commercial KPI analytics."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def load_tables(
        self,
        products: pd.DataFrame,
        reps: pd.DataFrame,
        targets: pd.DataFrame,
        clean_sales: pd.DataFrame,
        quarantined_sales: pd.DataFrame | None = None,
    ) -> None:
        """Persist star-schema tables and create analytical indexes."""
        with sqlite3.connect(self.db_path) as conn:
            products.to_sql("dim_products", conn, if_exists="replace", index=False)
            reps.to_sql("dim_reps", conn, if_exists="replace", index=False)
            targets.to_sql("fact_targets", conn, if_exists="replace", index=False)
            clean_sales.to_sql("fact_sales", conn, if_exists="replace", index=False)

            if quarantined_sales is not None:
                quarantined_sales.to_sql("quarantine_sales", conn, if_exists="replace", index=False)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_date ON fact_sales(order_date)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_region ON fact_sales(region)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_product ON fact_sales(product_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sales_rep ON fact_sales(rep_id)")
            conn.commit()

    def query_daily_kpis(self) -> pd.DataFrame:
        """Aggregate daily commercial KPIs ordered chronologically."""
        sql = """
        SELECT
            order_date,
            COUNT(DISTINCT order_id) AS order_count,
            SUM(quantity) AS units_sold,
            ROUND(SUM(gross_revenue), 2) AS gross_revenue,
            ROUND(SUM(net_revenue), 2) AS net_revenue,
            ROUND(SUM(cogs), 2) AS cogs,
            ROUND(SUM(gross_margin), 2) AS gross_margin,
            ROUND(CASE WHEN SUM(net_revenue) > 0
                THEN (SUM(gross_margin) / SUM(net_revenue)) * 100.0
                ELSE 0.0 END, 2) AS margin_pct,
            ROUND(AVG(discount_pct) * 100.0, 2) AS avg_discount_pct,
            ROUND(SUM(net_revenue) / COUNT(DISTINCT order_id), 2) AS avg_order_value
        FROM fact_sales
        GROUP BY order_date
        ORDER BY order_date ASC
        """
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(sql, conn)

    def query_monthly_regional_performance(self) -> pd.DataFrame:
        """Compute monthly revenue, target attainment, margin, and MoM growth per region."""
        sql = """
        WITH monthly_actuals AS (
            SELECT
                SUBSTR(order_date, 1, 7) AS month,
                region,
                COUNT(DISTINCT order_id) AS order_count,
                ROUND(SUM(net_revenue), 2) AS net_revenue,
                ROUND(SUM(gross_margin), 2) AS gross_margin,
                ROUND(CASE WHEN SUM(net_revenue) > 0
                    THEN (SUM(gross_margin) / SUM(net_revenue)) * 100.0
                    ELSE 0.0 END, 2) AS margin_pct
            FROM fact_sales
            GROUP BY SUBSTR(order_date, 1, 7), region
        ),
        joined AS (
            SELECT
                a.month,
                a.region,
                a.order_count,
                a.net_revenue,
                t.revenue_target,
                ROUND((a.net_revenue / NULLIF(t.revenue_target, 0)) * 100.0, 2) AS target_attainment_pct,
                a.gross_margin,
                a.margin_pct,
                t.margin_target_pct,
                LAG(a.net_revenue) OVER (PARTITION BY a.region ORDER BY a.month) AS prev_month_revenue
            FROM monthly_actuals a
            LEFT JOIN fact_targets t
                ON a.month = t.month AND a.region = t.region
        )
        SELECT
            month,
            region,
            order_count,
            net_revenue,
            revenue_target,
            target_attainment_pct,
            gross_margin,
            margin_pct,
            margin_target_pct,
            ROUND(((net_revenue - prev_month_revenue) / NULLIF(prev_month_revenue, 0)) * 100.0, 2) AS mom_growth_pct
        FROM joined
        ORDER BY month ASC, region ASC
        """
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(sql, conn)

    def query_channel_mix(self) -> pd.DataFrame:
        """Compute revenue, margin, and revenue share by sales channel."""
        sql = """
        WITH totals AS (
            SELECT SUM(net_revenue) AS total_rev FROM fact_sales
        )
        SELECT
            f.channel,
            COUNT(DISTINCT f.order_id) AS order_count,
            SUM(f.quantity) AS units_sold,
            ROUND(SUM(f.net_revenue), 2) AS net_revenue,
            ROUND(SUM(f.gross_margin), 2) AS gross_margin,
            ROUND((SUM(f.net_revenue) / NULLIF(t.total_rev, 0)) * 100.0, 2) AS revenue_share_pct,
            ROUND(AVG(f.discount_pct) * 100.0, 2) AS avg_discount_pct
        FROM fact_sales f
        CROSS JOIN totals t
        GROUP BY f.channel, t.total_rev
        ORDER BY net_revenue DESC
        """
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(sql, conn)

    def query_rep_leaderboard(self) -> pd.DataFrame:
        """Rank sales representatives by net revenue and gross margin."""
        sql = """
        SELECT
            r.rep_id,
            r.rep_name,
            r.region,
            r.monthly_quota,
            COUNT(DISTINCT f.order_id) AS order_count,
            ROUND(SUM(f.net_revenue), 2) AS total_net_revenue,
            ROUND(SUM(f.gross_margin), 2) AS total_gross_margin,
            ROUND(AVG(f.discount_pct) * 100.0, 2) AS avg_discount_pct
        FROM dim_reps r
        LEFT JOIN fact_sales f ON r.rep_id = f.rep_id
        GROUP BY r.rep_id, r.rep_name, r.region, r.monthly_quota
        ORDER BY total_net_revenue DESC
        """
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(sql, conn)
