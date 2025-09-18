
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ts_anom.config.base import BaseConfig


@dataclass
class DataConfig(BaseConfig):
    """
    Configuration for data loading and preprocessing.
    """

    loader_name: str
    loader_config: Optional[Dict[str, Any]] = None
    transform_name: Optional[str] = None
    transform_config: Optional[Dict[str, Any]] = None
    filepath: Optional[str] = None
    # Add other data-related parameters as needed
