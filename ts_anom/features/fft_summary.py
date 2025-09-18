
from typing import List

import numpy as np
import pandas as pd

from ts_anom.core.registry import FEATURIZER_REGISTRY
from ts_anom.core.types import TimeSerie
from ts_anom.features.base import BaseFeaturizer


@FEATURIZER_REGISTRY.register("fft_summary")
class FFTSummaryFeaturizer(BaseFeaturizer):
    """
    A featurizer that extracts summary statistics from the FFT of the time series.
    """

    def __init__(self, summary_stats: List[str] = ["mean", "std", "max"]):
        self.summary_stats = summary_stats

    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Compute the FFT and extract summary statistics.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: The FFT summary statistics.
        """
        if isinstance(ts, pd.DataFrame):
            if ts.shape[1] > 1:
                raise ValueError(
                    "FFTSummaryFeaturizer only supports univariate time series."
                )
            ts = ts.iloc[:, 0]

        fft_coeffs = np.fft.fft(ts)
        fft_freq = np.fft.fftfreq(len(ts))

        features = pd.DataFrame(index=[0])
        for stat in self.summary_stats:
            features[f"fft_{stat}"] = getattr(np, stat)(np.abs(fft_coeffs))

        return features
