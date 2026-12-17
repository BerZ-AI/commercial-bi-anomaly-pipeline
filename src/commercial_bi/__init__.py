"""Commercial BI Anomaly Detection & Forecasting Pipeline."""

from commercial_bi.config import PipelineConfig
from commercial_bi.pipeline import PipelineResult, run_pipeline

__all__ = ["PipelineConfig", "PipelineResult", "run_pipeline"]
__version__ = "0.1.0"
