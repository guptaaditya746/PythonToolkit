# ts_anom/features/lag_features.py

import pandas as pd
from typing import List

from ts_anom.features.base import BaseFeaturizer
from ts_anom.core.types import TimeSerie
from ts_anom.core.registry import FEATURIZER_REGISTRY

@FEATURIZER_REGISTRY.register("lag_features")
class LagFeaturizer(BaseFeaturizer):
    """
    A featurizer that creates lagged features for a time series.
    """

    def __init__(self, lags: List[int]):
        """
        Args:
            lags (List[int]): A list of integer lags to create. E.g., [1, 7, 14].
        """
        if not all(isinstance(lag, int) and lag > 0 for lag in lags):
            raise ValueError("All lags must be positive integers.")
        self.lags = lags

    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Generates lagged features for the input time series.
        """
        if isinstance(ts, pd.DataFrame):
            if ts.shape[1] > 1:
                raise ValueError("LagFeaturizer only supports univariate time series.")
            ts_series = ts.iloc[:, 0]
        else:
            ts_series = ts

        feature_df = pd.DataFrame(index=ts_series.index)

        for lag in self.lags:
            feature_df[f'lag_{lag}'] = ts_series.shift(lag)

        # Shifting creates NaNs at the beginning. We'll back-fill them.
        feature_df.bfill(inplace=True)

        return feature_df