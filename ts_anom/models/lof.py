
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

from ts_anom.core.registry import MODEL_REGISTRY
from ts_anom.core.types import AnomalyScores, TimeSerie
from ts_anom.models.base import BaseModel


@MODEL_REGISTRY.register("lof")
class LOFModel(BaseModel):
    """
    An anomaly detection model based on the Local Outlier Factor (LOF) algorithm.
    """

    def __init__(self, **kwargs):
        self.model = LocalOutlierFactor(**kwargs)

    def fit(self, ts: TimeSerie):
        """
        Fit the LOF model. For LOF, this is a no-op.

        Args:
            ts (TimeSerie): The training time series.
        """
        pass

    def predict(self, ts: TimeSerie) -> AnomalyScores:
        """
        Predict anomaly scores using the LOF model.

        Args:
            ts (TimeSerie): The time series to predict on.

        Returns:
            AnomalyScores: The anomaly scores for the time series.
        """
        scores = self.model.fit_predict(ts)
        # The scores are inverted to be consistent with other models (higher score = more anomalous)
        return pd.Series(-self.model.negative_outlier_factor_, index=ts.index)
