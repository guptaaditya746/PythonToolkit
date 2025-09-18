
from abc import ABC, abstractmethod

from ts_anom.core.types import AnomalyScores


class BaseThresholder(ABC):
    """
    Abstract base class for all thresholding strategies.
    """

    @abstractmethod
    def find_threshold(self, scores: AnomalyScores) -> float:
        """
        Find the threshold for the given anomaly scores.

        Args:
            scores (AnomalyScores): The anomaly scores.

        Returns:
            float: The threshold value.
        """
        raise NotImplementedError

    def __call__(self, scores: AnomalyScores) -> float:
        """
        Make the thresholder callable.
        """
        return self.find_threshold(scores)
