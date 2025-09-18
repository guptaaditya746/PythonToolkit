
import numpy as np

from ts_anom.core.registry import THRESHOLDER_REGISTRY
from ts_anom.core.types import AnomalyScores
from ts_anom.thresholds.base import BaseThresholder


@THRESHOLDER_REGISTRY.register("quantile")
class QuantileThresholder(BaseThresholder):
    """
    A thresholder that uses a quantile of the anomaly scores.
    """

    def __init__(self, quantile: float = 0.95):
        self.quantile = quantile

    def find_threshold(self, scores: AnomalyScores) -> float:
        """
        Find the threshold by calculating a quantile of the anomaly scores.

        Args:
            scores (AnomalyScores): The anomaly scores.

        Returns:
            float: The threshold value.
        """
        return np.quantile(scores, self.quantile)
