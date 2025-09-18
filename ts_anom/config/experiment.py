
from dataclasses import dataclass
from typing import Optional

from ts_anom.config.base import BaseConfig
from ts_anom.config.data import DataConfig
from ts_anom.config.explain import ExplainConfig
from ts_anom.config.features import FeaturesConfig
from ts_anom.config.model import ModelConfig
from ts_anom.config.threshold import ThresholdConfig


@dataclass
class ExperimentConfig(BaseConfig):
    """
    High-level configuration for an entire anomaly detection and explanation experiment.
    """

    data: DataConfig
    features: FeaturesConfig
    model: ModelConfig
    threshold: ThresholdConfig
    explain: Optional[ExplainConfig] = None
    # Add other experiment-wide parameters like random_seed, output_dir, etc.
