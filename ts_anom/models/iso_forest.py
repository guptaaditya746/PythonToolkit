
import pandas as pd
from sklearn.ensemble import IsolationForest

from ts_anom.core.registry import MODEL_REGISTRY
from ts_anom.core.types import AnomalyScores, TimeSerie
from ts_anom.models.base import BaseModel


@MODEL_REGISTRY.register("iso_forest")
class IsolationForestModel(BaseModel):
    """
    An anomaly detection model based on the Isolation Forest algorithm.
    """

    def __init__(self, **kwargs):
        self.model = IsolationForest(**kwargs)

    def fit(self, ts: TimeSerie):
        """
        Fit the Isolation Forest model.

        Args:
            ts (TimeSerie): The training time series.
        """
        self.model.fit(ts)

    def predict(self, ts: TimeSerie) -> AnomalyScores:
        """
        Predict anomaly scores using the Isolation Forest model.

        Args:
            ts (TimeSerie): The time series to predict on.

        Returns:
            AnomalyScores: The anomaly scores for the time series.
        """
        scores = self.model.decision_function(ts)
        # The scores are inverted to be consistent with other models (higher score = more anomalous)
        return pd.Series(-scores, index=ts.index)
