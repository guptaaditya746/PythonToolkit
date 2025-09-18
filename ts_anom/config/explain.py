from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ts_anom.config.base import BaseConfig


@dataclass
class ConstraintConfig(BaseConfig):
    """Configuration for a single counterfactual constraint."""
    constraint_name: str
    constraint_config: Optional[Dict[str, Any]] = None


@dataclass
class ExplainConfig(BaseConfig):
    """
    Configuration for the counterfactual explanation method.
    """
    method_name: str
    method_config: Optional[Dict[str, Any]] = None
    constraints: List[ConstraintConfig] = field(default_factory=list)
    seed_init_name: str = "random"
    seed_init_config: Optional[Dict[str, Any]] = None
