
import pandas as pd
from pyod.models.hbos import HBOS

from ts_anom.core.registry import MODEL_REGISTRY
from ts_anom.core.types import AnomalyScores, TimeSerie
from ts_anom.models.base import BaseModel


@MODEL_REGISTRY.register("hbos")
class HBOSModel(BaseModel):
    """
    An anomaly detection model based on the Histogram-based Outlier Score (HBOS) algorithm.
    """

    def __init__(self, **kwargs):
        self.model = HBOS(**kwargs)

    def fit(self, ts: TimeSerie):
        """
        Fit the HBOS model.

        Args:
            ts (TimeSerie): The training time series.
        """
        self.model.fit(ts)

    def predict(self, ts: TimeSerie) -> AnomalyScores:
        """
        Predict anomaly scores using the HBOS model.

        Args:
            ts (TimeSerie): The time series to predict on.

        Returns:
            AnomalyScores: The anomaly scores for the time series.
        """
        scores = self.model.decision_function(ts)
        return pd.Series(scores, index=ts.index)
