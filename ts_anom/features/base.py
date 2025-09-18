
from abc import ABC, abstractmethod

import pandas as pd

from ts_anom.core.types import TimeSerie


class BaseFeaturizer(ABC):
    """
    Abstract base class for all featurizers.
    """

    @abstractmethod
    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Transform the time series to extract features.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: The time series with extracted features.
        """
        raise NotImplementedError

    def __call__(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Make the featurizer callable.
        """
        return self.transform(ts)
