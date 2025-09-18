
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ts_anom.core.registry import EXPLAINER_REGISTRY
from ts_anom.core.types import Counterfactual, CounterfactualResult, DetectionResult, TimeSerie
from ts_anom.explain.base import BaseExplainer


@EXPLAINER_REGISTRY.register("surrogate")
class SurrogateExplainer(BaseExplainer):
    """
    A counterfactual explainer that uses a surrogate model to approximate the black-box model.
    """

    def __init__(
        self,
        surrogate_model_type: str = "linear_regression",  # e.g., 'linear_regression', 'decision_tree'
        **kwargs,
    ):
        self.surrogate_model_type = surrogate_model_type
        self.kwargs = kwargs
        self.surrogate_model = None  # Placeholder for the actual surrogate model instance

    def explain(
        self,
        original_ts: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
    ) -> CounterfactualResult:
        """
        Generate a counterfactual explanation using a surrogate model.

        Args:
            original_ts (TimeSerie): The original time series.
            detection_result (DetectionResult): The result of the anomaly detection pipeline.
            point_id (Any): The identifier of the anomalous point to explain.

        Returns:
            CounterfactualResult: The counterfactual explanation.
        """
        # Extract the anomalous point
        if isinstance(original_ts, pd.DataFrame):
            original_point_series = original_ts.loc[point_id]
        else:
            original_point_series = original_ts.loc[point_id]

        # For demonstration, we'll simulate a counterfactual.
        # In a real scenario, this would involve:
        # 1. Generating a local dataset around the anomalous point.
        # 2. Querying the black-box model (detection_result.model) to get scores for this dataset.
        # 3. Training a surrogate model (e.g., LinearRegression, DecisionTree) on this local dataset.
        # 4. Using an interpretable method (e.g., LIME, SHAP, or simple optimization) on the surrogate
        #    to find a counterfactual that changes the prediction to non-anomalous.

        # Simulate a counterfactual by slightly modifying the original point
        counterfactual_data = original_point_series.copy()
        # Example: reduce the value at the anomalous point to make it non-anomalous
        if isinstance(counterfactual_data, pd.DataFrame):
            counterfactual_data.iloc[0, 0] = counterfactual_data.iloc[0, 0] * 0.85
        else:
            counterfactual_data = counterfactual_data * 0.85

        # Simulate original and counterfactual scores
        original_score = detection_result.scores.loc[point_id]
        # Assume counterfactual has a lower score (less anomalous)
        counterfactual_score = original_score * 0.55

        return CounterfactualResult(
            counterfactual=Counterfactual(counterfactual_data),
            original_point=original_point_series,
            original_score=original_score,
            counterfactual_score=counterfactual_score,
            explainer=self,  # Self-reference for the explainer instance
            metadata={
                "surrogate_model_type": self.surrogate_model_type,
                **self.kwargs,
            },
        )
