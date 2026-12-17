"""KPI anomaly detection using rolling statistical Z-scores and Isolation Forest."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class KPIAnomalyDetector:
    """Detects univariate and multivariate anomalies in daily commercial KPIs."""

    def __init__(
        self,
        zscore_threshold: float = 2.5,
        contamination: float = 0.04,
        rolling_window: int = 28,
        random_state: int = 42,
    ) -> None:
        self.zscore_threshold = zscore_threshold
        self.contamination = contamination
        self.rolling_window = rolling_window
        self.random_state = random_state

    def detect(self, daily_kpis: pd.DataFrame) -> pd.DataFrame:
        """Flag anomalous days using rolling Z-scores and Isolation Forest."""
        if daily_kpis.empty:
            return daily_kpis.copy()

        df = daily_kpis.sort_values("order_date").reset_index(drop=True).copy()

        # 1. Rolling Z-score on net_revenue, avg_discount_pct, margin_pct
        for col in ("net_revenue", "avg_discount_pct", "margin_pct"):
            rolling_mean = df[col].rolling(window=self.rolling_window, min_periods=7).mean().shift(1)
            rolling_std = df[col].rolling(window=self.rolling_window, min_periods=7).std(ddof=0).shift(1)
            # Fallback to global stats for initial warm-up rows
            rolling_mean = rolling_mean.fillna(df[col].mean())
            rolling_std = rolling_std.fillna(df[col].std(ddof=0)).replace(0.0, 1e-6)
            df[f"{col}_zscore"] = ((df[col] - rolling_mean) / rolling_std).round(3)

        df["is_zscore_anomaly"] = (
            (df["net_revenue_zscore"].abs() >= self.zscore_threshold)
            | (df["avg_discount_pct_zscore"].abs() >= self.zscore_threshold)
            | (df["margin_pct_zscore"].abs() >= self.zscore_threshold)
        )

        # 2. Multivariate Isolation Forest
        feature_cols = ["net_revenue", "order_count", "margin_pct", "avg_discount_pct", "avg_order_value"]
        X = df[feature_cols].fillna(0.0).to_numpy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if len(df) >= 15:
            model = IsolationForest(
                contamination=self.contamination,
                random_state=self.random_state,
                n_estimators=150,
            )
            preds = model.fit_predict(X_scaled)
            # Negative decision_function means more anomalous; invert so higher = more anomalous
            scores = -model.decision_function(X_scaled)
            df["is_iforest_anomaly"] = preds == -1
            df["iforest_anomaly_score"] = np.round(scores, 4)
        else:
            df["is_iforest_anomaly"] = False
            df["iforest_anomaly_score"] = 0.0

        df["is_anomaly"] = df["is_zscore_anomaly"] | df["is_iforest_anomaly"]
        df["anomaly_type"] = df.apply(self._classify_anomaly, axis=1)
        df["severity"] = df.apply(self._assign_severity, axis=1)
        return df

    def _classify_anomaly(self, row: pd.Series) -> str:
        if not row["is_anomaly"]:
            return "Normal"
        if row["avg_discount_pct_zscore"] >= self.zscore_threshold or row["margin_pct_zscore"] <= -self.zscore_threshold:
            return "Discount/Margin Erosion"
        if row["net_revenue_zscore"] >= self.zscore_threshold:
            return "Revenue Spike"
        if row["net_revenue_zscore"] <= -self.zscore_threshold:
            return "Revenue Drop"
        return "Multivariate Outlier"

    @staticmethod
    def _assign_severity(row: pd.Series) -> str:
        if not row["is_anomaly"]:
            return "NONE"
        if row["is_zscore_anomaly"] and row["is_iforest_anomaly"]:
            return "HIGH"
        if abs(row["net_revenue_zscore"]) >= 3.0 or abs(row["avg_discount_pct_zscore"]) >= 3.0:
            return "HIGH"
        return "MEDIUM"
