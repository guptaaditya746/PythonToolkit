
import numpy as np
from sklearn.metrics import f1_score

from ts_anom.core.registry import THRESHOLDER_REGISTRY
from ts_anom.core.types import AnomalyLabels, AnomalyScores
from ts_anom.thresholds.base import BaseThresholder


@THRESHOLDER_REGISTRY.register("fscore")
class FScoreThresholder(BaseThresholder):
    """
    A thresholder that finds the optimal threshold by maximizing the F1-score.
    Requires true anomaly labels for calibration.
    """

    def __init__(self, true_labels: AnomalyLabels):
        self.true_labels = true_labels

    def find_threshold(self, scores: AnomalyScores) -> float:
        """
        Find the optimal threshold by maximizing the F1-score.

        Args:
            scores (AnomalyScores): The anomaly scores.

        Returns:
            float: The optimal threshold value.
        """
        if len(scores) != len(self.true_labels):
            raise ValueError(
                "Length of scores and true_labels must be the same for FScoreThresholder."
            )

        thresholds = np.unique(scores)
        best_f1 = -1
        best_threshold = None

        for threshold in thresholds:
            predicted_labels = (scores > threshold).astype(int)
            f1 = f1_score(self.true_labels, predicted_labels)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        if best_threshold is None:
            # Fallback if no anomalies are detected or other edge cases
            return np.max(scores) + 1e-6  # A threshold that marks nothing as anomalous

        return best_threshold
