
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from ts_anom.core.registry import DATA_TRANSFORM_REGISTRY
from ts_anom.core.types import TimeSerie


class BaseDataTransform(ABC):
    """
    Abstract base class for all data transformations.
    """

    @abstractmethod
    def transform(self, data: TimeSerie) -> TimeSerie:
        """
        Apply the transformation to the data.

        Args:
            data (TimeSerie): The input time series data.

        Returns:
            TimeSerie: The transformed time series data.
        """
        raise NotImplementedError


@DATA_TRANSFORM_REGISTRY.register("standard_scaler")
class StandardScalerTransform(BaseDataTransform):
    """
    A data transformation that applies StandardScaler to the data.
    """

    def __init__(self, **kwargs):
        self.scaler = StandardScaler(**kwargs)

    def transform(self, data: TimeSerie) -> TimeSerie:
        """
        Apply StandardScaler to the data.

        Args:
            data (TimeSerie): The input time series data.

        Returns:
            TimeSerie: The scaled time series data.
        """
        if isinstance(data, pd.Series):
            # Reshape for StandardScaler if it's a Series
            scaled_data = self.scaler.fit_transform(data.values.reshape(-1, 1))
            return pd.Series(scaled_data.flatten(), index=data.index, name=data.name)
        elif isinstance(data, pd.DataFrame):
            scaled_data = self.scaler.fit_transform(data)
            return pd.DataFrame(scaled_data, index=data.index, columns=data.columns)
        else:
            raise TypeError("Unsupported data type for StandardScalerTransform.")
