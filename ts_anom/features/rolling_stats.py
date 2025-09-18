
from typing import List

import pandas as pd

from ts_anom.core.registry import FEATURIZER_REGISTRY
from ts_anom.core.types import TimeSerie
from ts_anom.features.base import BaseFeaturizer


@FEATURIZER_REGISTRY.register("rolling_stats")
class RollingStatsFeaturizer(BaseFeaturizer):
    """
    A featurizer that calculates rolling window statistics.
    """

    def __init__(self, window_size: int, stats: List[str] = ["mean", "std"]):
        self.window_size = window_size
        self.stats = stats

    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Calculate rolling statistics on the time series.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: The time series with rolling statistics as features.
        """
        if isinstance(ts, pd.Series):
            ts = ts.to_frame()

        features = pd.DataFrame(index=ts.index)
        for col in ts.columns:
            for stat in self.stats:
                features[f"{col}_rolling_{stat}_{self.window_size}"] = (
                    ts[col].rolling(window=self.window_size).agg(stat)
                )
        return features.bfill()
