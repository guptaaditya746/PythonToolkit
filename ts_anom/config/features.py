
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ts_anom.config.base import BaseConfig


@dataclass
class FeaturesConfig(BaseConfig):
    """
    Configuration for feature extraction.
    """

    featurizer_name: str
    featurizer_config: Optional[Dict[str, Any]] = None
