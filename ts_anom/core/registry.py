
from typing import Any, Callable, Dict, Type


class Registry:
    """
    A generic registry to store and retrieve classes or functions by name.
    """

    def __init__(self, name: str):
        self.name = name
        self._registry: Dict[str, Any] = {}

    def register(self, name: str) -> Callable:
        """
        A decorator to register a class or function.

        Args:
            name (str): The name to register the object with.

        Returns:
            Callable: The decorator.
        """

        def decorator(obj: Any) -> Any:
            if name in self._registry:
                raise ValueError(f"{self.name} already contains an object with name '{name}'.")
            self._registry[name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        """
        Get a class or function from the registry by name.

        Args:
            name (str): The name of the object to retrieve.

        Returns:
            Any: The registered object.
        """
        if name not in self._registry:
            raise ValueError(f"{self.name} does not contain an object with name '{name}'.")
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __iter__(self):
        return iter(self._registry.items())


# Create registries for each component type
MODEL_REGISTRY = Registry("Model")
FEATURIZER_REGISTRY = Registry("Featurizer")
THRESHOLDER_REGISTRY = Registry("Thresholder")
EXPLAINER_REGISTRY = Registry("Explainer")
DATA_LOADER_REGISTRY = Registry("DataLoader")
DATA_TRANSFORM_REGISTRY = Registry("DataTransform")
TDA_FEATURIZER_REGISTRY = Registry("TDAFeaturizer")
TDA_PENALTY_REGISTRY = Registry("TDAPenalty")
