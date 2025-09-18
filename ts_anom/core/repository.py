
import os
import pickle
from typing import Any


class Repository:
    """
    A repository for saving and loading experiment artifacts.
    """

    def __init__(self, base_dir: str = "artifacts"):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def _get_filepath(self, artifact_name: str) -> str:
        """
        Get the full filepath for an artifact.
        """
        return os.path.join(self.base_dir, artifact_name + ".pkl")

    def save(self, obj: Any, artifact_name: str):
        """
        Save an object to the repository.
        """
        filepath = self._get_filepath(artifact_name)
        with open(filepath, "wb") as f:
            pickle.dump(obj, f)

    def load(self, artifact_name: str) -> Any:
        """
        Load an object from the repository.
        """
        filepath = self._get_filepath(artifact_name)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Artifact '{artifact_name}' not found in repository.")
        with open(filepath, "rb") as f:
            return pickle.load(f)

    def save_model(self, model: Any, name: str):
        self.save(model, f"model_{name}")

    def load_model(self, name: str) -> Any:
        return self.load(f"model_{name}")

    def save_scores(self, scores: Any, name: str):
        self.save(scores, f"scores_{name}")

    def load_scores(self, name: str) -> Any:
        return self.load(f"scores_{name}")

    def save_threshold(self, threshold: Any, name: str):
        self.save(threshold, f"threshold_{name}")

    def load_threshold(self, name: str) -> Any:
        return self.load(f"threshold_{name}")

    def save_counterfactual(self, cf: Any, name: str):
        self.save(cf, f"cf_{name}")

    def load_counterfactual(self, name: str) -> Any:
        return self.load(f"cf_{name}")
