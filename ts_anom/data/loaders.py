
from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd

from ts_anom.core.registry import DATA_LOADER_REGISTRY
from ts_anom.core.types import TimeSerie


class BaseDataLoader(ABC):
    """
    Abstract base class for all data loaders.
    """

    @abstractmethod
    def load(self, filepath: str, **kwargs) -> TimeSerie:
        """
        Load data from a specified source.

        Args:
            filepath (str): The path to the data source.
            **kwargs: Additional arguments for the loading function.

        Returns:
            TimeSerie: The loaded time series data.
        """
        raise NotImplementedError


@DATA_LOADER_REGISTRY.register("csv_loader")
class CSVDataLoader(BaseDataLoader):
    """
    A data loader for CSV files.
    """

    def load(self, filepath: str, **kwargs) -> TimeSerie:
        """
        Load data from a CSV file into a pandas DataFrame.

        Args:
            filepath (str): The path to the CSV file.
            **kwargs: Additional arguments for pandas.read_csv.

        Returns:
            TimeSerie: The loaded time series data as a pandas DataFrame.
        """
        return pd.read_csv(filepath, **kwargs)
