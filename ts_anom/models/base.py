
from abc import ABC, abstractmethod

import pandas as pd

from ts_anom.core.types import AnomalyScores, TimeSerie


class BaseModel(ABC):
    """
    Abstract base class for all anomaly detection models.
    """

    @abstractmethod
    def fit(self, ts: TimeSerie):
        """
        Fit the model to the training data.

        Args:
            ts (TimeSerie): The training time series.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, ts: TimeSerie) -> AnomalyScores:
        """
        Predict anomaly scores for a new time series.

        Args:
            ts (TimeSerie): The time series to predict on.

        Returns:
            AnomalyScores: The anomaly scores for the time series.
        """
        raise NotImplementedError

    def fit_predict(self, ts: TimeSerie) -> AnomalyScores:
        """
        Fit the model and predict anomaly scores.

        Args:
            ts (TimeSerie): The time series to fit and predict on.

        Returns:
            AnomalyScores: The anomaly scores for the time series.
        """
        self.fit(ts)
        return self.predict(ts)
