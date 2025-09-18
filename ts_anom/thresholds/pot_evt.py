
import numpy as np
from scipy.stats import genpareto

from ts_anom.core.registry import THRESHOLDER_REGISTRY
from ts_anom.core.types import AnomalyScores
from ts_anom.thresholds.base import BaseThresholder


@THRESHOLDER_REGISTRY.register("pot_evt")
class POTEVTThresholder(BaseThresholder):
    """
    A thresholder based on the Peaks-Over-Threshold (POT) method with Extreme Value Theory (EVT).
    """

    def __init__(self, q: float = 0.95, risk: float = 0.01):
        self.q = q
        self.risk = risk

    def find_threshold(self, scores: AnomalyScores) -> float:
        """
        Find the threshold by fitting a Generalized Pareto Distribution (GPD) to the tail of the scores.

        Args:
            scores (AnomalyScores): The anomaly scores.

        Returns:
            float: The threshold value.
        """
        threshold_init = np.quantile(scores, self.q)
        exceedances = scores[scores > threshold_init] - threshold_init

        shape, loc, scale = genpareto.fit(exceedances)

        # Calculate the threshold for the desired risk level
        prob_exceed = self.risk / (1 - self.q)
        threshold = threshold_init + genpareto.ppf(1 - prob_exceed, shape, loc, scale)

        return threshold
