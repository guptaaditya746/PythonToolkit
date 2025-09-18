
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ts_anom.config.base import BaseConfig


@dataclass
class ThresholdConfig(BaseConfig):
    """
    Configuration for the thresholding strategy.
    """

    thresholder_name: str
    thresholder_config: Optional[Dict[str, Any]] = None
