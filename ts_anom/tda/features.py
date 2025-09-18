
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ts_anom.core.registry import TDA_FEATURIZER_REGISTRY
from ts_anom.core.types import TimeSerie

# Assuming a TDA library like 'gudhi' or 'ripser' is available
# import gudhi


class BaseTDAFeaturizer(ABC):
    """
    Abstract base class for all TDA featurizers.
    """

    @abstractmethod
    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Transform the time series to extract TDA features.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: The time series with extracted TDA features.
        """
        raise NotImplementedError

    def __call__(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Make the TDA featurizer callable.
        """
        return self.transform(ts)


@TDA_FEATURIZER_REGISTRY.register("persistence_diagram")
class PersistenceDiagramFeaturizer(BaseTDAFeaturizer):
    """
    A TDA featurizer that extracts persistence diagrams from time series.
    """

    def __init__(self, dim: int = 1, resolution: int = 100, **kwargs):
        self.dim = dim
        self.resolution = resolution
        self.kwargs = kwargs

    def transform(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Extract persistence diagrams from the time series.

        Args:
            ts (TimeSerie): The input time series.

        Returns:
            pd.DataFrame: A DataFrame where each row is a persistence diagram feature vector.
        """
        if isinstance(ts, pd.Series):
            ts = ts.to_frame()

        # Placeholder for TDA feature extraction
        # In a real implementation, this would involve:
        # 1. Creating a point cloud from the time series (e.g., using sliding window embedding).
        # 2. Computing persistent homology (e.g., using gudhi.RipsComplex).
        # 3. Extracting persistence diagrams.
        # 4. Vectorizing the persistence diagrams (e.g., using persistence images, Betti curves).

        # For demonstration, return a dummy DataFrame
        features = pd.DataFrame(
            np.random.rand(len(ts), self.resolution), index=ts.index
        )
        features.columns = [f"pd_feature_{i}" for i in range(self.resolution)]
        return features
