
import pandas as pd
from statsmodels.tsa.seasonal import STL

from ts_anom.core.registry import FEATURIZER_REGISTRY
from ts_anom.core.types import TimeSerie
from ts_anom.features.base import BaseFeaturizer


@FEATURIZER_REGISTRY.register("stl_residuals")
class STLResidualsFeaturizer(BaseFeaturizer):
    """
    A featurizer that uses STL decomposition to extract the residual component.
    """

    def __init__(self, period: int):
        self.period = period

    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Perform STL decomposition and return the residual component.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: The residual component of the time series.
        """
        if isinstance(ts, pd.DataFrame):
            if ts.shape[1] > 1:
                raise ValueError(
                    "STLResidualsFeaturizer only supports univariate time series."
                )
            ts = ts.iloc[:, 0]

        stl = STL(ts, period=self.period)
        result = stl.fit()
        residuals = result.resid

        return residuals.to_frame(name="stl_residuals")
