# Commercial BI Anomaly & Forecasting Pipeline

An end-to-end, modular Python analytics pipeline for **Commercial Control**, **Data Quality Assurance**, **KPI Anomaly Detection**, and **Sales Forecasting**, producing SQLite analytical marts and star-schema CSV datasets ready for **Power BI** and **Tableau**.

---

## Architecture

```mermaid
flowchart LR
    A[Synthetic Commercial Generator] --> B[Data Quality & Schema Gate]
    B -->|Quarantined Rows| Q[(SQLite: quarantine_sales)]
    B -->|Clean Records| W[(SQLite Analytical Warehouse)]
    W --> C[SQL KPI Marts]
    C --> D[KPI Anomaly Detector<br/>Rolling Z-Score + Isolation Forest]
    C --> E[Sales Forecaster<br/>Seasonal-Trend Ridge + Backtest]
    D --> F[BI Star-Schema CSV Exporter]
    E --> F
    W --> F
    B -->|Quality Scorecard| F
    F --> G[Power BI / Tableau Dashboards]
```

---

## Key Capabilities

- **Realistic Synthetic Commercial Dataset (`data_generator.py`)**: Generates multi-regional (`AMER`, `EMEA`, `APAC`, `LATAM`) B2B/B2C sales transactions, product catalogs, sales representatives, and monthly revenue/margin targets with weekly/annual seasonality, plus controlled data-quality defects and KPI anomalies.
- **Data Quality & Consistency Gate (`validation.py`)**: Validates required schemas, null critical keys, duplicate `order_id`s, positive quantities, discount bounds (`[0, 1]`), revenue arithmetic consistency, and referential integrity against `dim_products` and `dim_reps`. Defective records are quarantined with explicit reason codes rather than silently polluting downstream KPIs.
- **SQLite Analytical Warehouse (`warehouse.py`)**: Persists normalized star-schema tables with indexes and executes SQL KPI marts for daily rollups, monthly regional quota attainment, month-over-month (`MoM`) growth via SQL window functions, channel mix, and representative leaderboards.
- **Hybrid KPI Anomaly Detection (`anomaly_detection.py`)**: Combines rolling 28-day statistical Z-scores (`net_revenue`, `avg_discount_pct`, `margin_pct`) with multivariate `IsolationForest` scoring to classify anomalies (`Revenue Spike`, `Revenue Drop`, `Discount/Margin Erosion`, `Multivariate Outlier`) and assign severity (`HIGH`, `MEDIUM`).
- **Time-Series Sales Forecasting (`forecasting.py`)**: Uses Fourier weekly/annual seasonality + linear trend Ridge regression with a trailing holdout backtest (`MAE`, `RMSE`, `MAPE`) and 95% prediction intervals.
- **BI-Ready Star-Schema Export (`exporter.py`)**: Outputs clean UTF-8 CSVs (`dim_date`, `dim_products`, `dim_reps`, `fact_sales`, `fact_targets`, `mart_monthly_regional_performance`, `mart_channel_mix`, `mart_kpi_anomalies`, `mart_sales_forecast`, `data_quality_report`) designed for direct ingestion into Power BI or Tableau.

---

## Project Structure

```text
commercial-bi-anomaly-pipeline/
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── commercial_bi/
│       ├── __init__.py
│       ├── config.py
│       ├── data_generator.py
│       ├── validation.py
│       ├── warehouse.py
│       ├── anomaly_detection.py
│       ├── forecasting.py
│       ├── exporter.py
│       └── pipeline.py
└── tests/
    ├── test_data_generator.py
    ├── test_validation.py
    ├── test_warehouse.py
    ├── test_anomaly_detection.py
    ├── test_forecasting.py
    └── test_pipeline.py
```

---

## Quickstart

### Local Execution

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full pipeline
PYTHONPATH=src python -m commercial_bi.pipeline --output-dir outputs --days 540 --horizon 30
```

### Docker Execution

```bash
docker build -t commercial-bi-pipeline .
docker run --rm -v "$(pwd)/outputs:/app/outputs" commercial-bi-pipeline
```

---

## Running Tests

```bash
pytest
```

---

## Output Artifacts

After running the pipeline, the following artifacts are generated under `outputs/`:

| Artifact | Description |
| :--- | :--- |
| `commercial_dw.sqlite` | Indexed SQLite warehouse containing `dim_*`, `fact_*`, and `quarantine_sales` tables |
| `bi_exports/dim_date.csv` | Calendar dimension covering historical and forecast dates |
| `bi_exports/dim_products.csv` | Product catalog with unit pricing, cost, and target margins |
| `bi_exports/dim_reps.csv` | Sales representative directory and monthly quotas |
| `bi_exports/fact_sales.csv` | Validated order-level sales transactions |
| `bi_exports/fact_targets.csv` | Monthly regional revenue and margin targets |
| `bi_exports/mart_monthly_regional_performance.csv` | Monthly revenue, quota attainment %, and MoM growth % |
| `bi_exports/mart_channel_mix.csv` | Revenue, margin, and share % by sales channel |
| `bi_exports/mart_kpi_anomalies.csv` | Daily KPIs with Z-scores, Isolation Forest scores, and anomaly classifications |
| `bi_exports/mart_sales_forecast.csv` | Historical actuals + 30-day forecast with 95% confidence bounds |
| `bi_exports/data_quality_report.csv` | Rule-by-rule validation summary and overall quality score |
