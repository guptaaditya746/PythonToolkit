
import yaml
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class BaseConfig:
    """
    Base class for all configuration objects, providing serialization/deserialization.
    """

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]):
        """
        Creates a config object from a dictionary.
        """
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, yaml_path: str):
        """
        Creates a config object from a YAML file.
        """
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Converts the config object to a dictionary.
        """
        return asdict(self)
