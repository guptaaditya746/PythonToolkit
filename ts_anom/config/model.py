
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ts_anom.config.base import BaseConfig


@dataclass
class ModelConfig(BaseConfig):
    """
    Configuration for the anomaly detection model.
    """

    model_name: str
    model_config: Optional[Dict[str, Any]] = None
