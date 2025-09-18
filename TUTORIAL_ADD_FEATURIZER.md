# Tutorial: Adding a New Custom Featurizer

The `ts_anom` framework is built for modularity, making it straightforward to add your own custom feature engineering methods. This tutorial will walk you through integrating a new featurizer. We'll use a simple "Lag Featurizer" as our example.

## The Core Concept: The `BaseFeaturizer` Interface

Any new featurizer must conform to the interface defined by `ts_anom.features.base.BaseFeaturizer`. This ensures it can be seamlessly plugged into the anomaly detection pipeline.

The key method you need to implement is:

*   `transform(self, ts: TimeSerie) -> pd.DataFrame`: This method receives the input time series (a pandas `DataFrame` or `Series`) and must return a pandas `DataFrame`. The index of the returned `DataFrame` should align with the input time series, and its columns should represent the newly created features.

## Step 1: Create Your Featurizer File

First, create a new Python file for your featurizer inside the `ts_anom/features/` directory. For our example, we'll create:

`ts_anom/features/lag_features.py`

## Step 2: Implement the Featurizer Class

Inside your new file, define your featurizer class. It must inherit from `BaseFeaturizer` and be decorated with `@FEATURIZER_REGISTRY.register("your-featurizer-name")` to make it available to the pipeline.

Let's build a `LagFeaturizer` that creates lagged versions of the time series. These lagged values are often useful features for time series models.

Here is the complete code for `ts_anom/features/lag_features.py`.

```python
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

        Args:
            ts (TimeSerie): The input time series (DataFrame or Series).

        Returns:
            pd.DataFrame: A DataFrame containing the lagged features.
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
```

### Key Points of the Implementation

*   **`@FEATURIZER_REGISTRY.register("lag_features")`**: This decorator registers our class with the name `"lag_features"`, which we'll use in the configuration.
*   **`__init__`**: It takes the `lags` list as a hyperparameter.
*   **`transform()`**: This method implements the core logic. It uses pandas' `.shift()` method to create the lagged features and returns them in a new `DataFrame`. It also includes a simple strategy (back-filling) to handle the `NaN` values created by the shift operation.

## Step 3: Make the Featurizer Discoverable

For the registry to find your new featurizer, you must import it in the `ts_anom/features/__init__.py` file. This ensures that when the `ts_anom.features` package is loaded, your class is read and registered.

Add the import and update the `__all__` list in `ts_anom/features/__init__.py`.

## Step 4: Use Your New Featurizer

Your new featurizer is now fully integrated. To use it in an experiment, simply update the configuration dictionary in your script (`demo.py` or `run_custom.py`).

Change the `exp_cfg` to use the registered name `"lag_features"` and provide its specific configuration:

```python
# In run_custom.py or demo.py

exp_cfg = {
    # --- Use the new featurizer ---
    "featurizer_name": "lag_features",
    "featurizer_config": {"lags": [1, 7, 24]},
    # ------------------------------

    "model_name": "iso_forest",
    "model_config": {"random_state": 42, "contamination": "auto"},
    
    "thresholder_name": "quantile",
    "thresholder_config": {"quantile": 0.99},
}
```

When you run the pipeline, it will now automatically instantiate `LagFeaturizer`, use it to generate features from your time series, and then pass those features to the anomaly detection model.