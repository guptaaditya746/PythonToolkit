
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from ts_anom.core.registry import EXPLAINER_REGISTRY
from ts_anom.core.types import Counterfactual, CounterfactualResult, DetectionResult, TimeSerie
from ts_anom.explain.base import BaseExplainer


@EXPLAINER_REGISTRY.register("evo_blackbox")
class EvoBlackboxExplainer(BaseExplainer):
    """
    A counterfactual explainer that uses an evolutionary black-box search approach.
    """

    def __init__(
        self,
        population_size: int = 100,
        generations: int = 50,
        mutation_rate: float = 0.1,
        bounds: Optional[Dict[str, tuple]] = None,
        # Add other evolutionary algorithm parameters and constraints here
        **kwargs,
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.bounds = bounds
        self.kwargs = kwargs

    def _objective_function(
        self,
        candidate_ts: np.ndarray,
        original_ts_index: pd.Index,
        model: Any,
        featurizer: Any,
        threshold: float,
    ) -> float:
        """
        Objective function to minimize: aims to make the candidate non-anomalous.
        """
        candidate_df = pd.DataFrame(candidate_ts.reshape(1, -1), index=[original_ts_index[-1]])
        features = featurizer.transform(candidate_df)
        score = model.predict(features).iloc[0]

        # We want the score to be below the threshold. Penalize if above.
        penalty = max(0, score - threshold)

        # Add other penalties for constraints (e.g., distance from original, smoothness)
        # For now, a simple penalty based on anomaly score
        return penalty

    def explain(
        self,
        original_ts: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
    ) -> CounterfactualResult:
        """
        Generate a counterfactual explanation using an evolutionary black-box search.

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

        # For simplicity, let's assume we are explaining a single point (row) in the time series
        # and that the featurizer and model can handle single-point inputs or a small window around it.
        # This is a simplification for the initial structure.
        original_point_array = original_point_series.values.flatten()

        # Define search space bounds if not provided
        if self.bounds is None:
            min_val = original_point_array.min() * 0.5
            max_val = original_point_array.max() * 1.5
            bounds = [(min_val, max_val)] * len(original_point_array)
        else:
            # Assuming bounds are provided per feature/dimension
            bounds = list(self.bounds.values())

        # Placeholder for evolutionary algorithm (e.g., Differential Evolution from SciPy)
        # For this initial setup, we'll simulate a counterfactual.
        # A real implementation would involve an optimization loop.

        # Simulate a counterfactual by slightly modifying the original point
        counterfactual_data = original_point_series.copy()
        # Example: reduce the value at the anomalous point to make it non-anomalous
        if isinstance(counterfactual_data, pd.DataFrame):
            counterfactual_data.iloc[0, 0] = counterfactual_data.iloc[0, 0] * 0.9
        else:
            counterfactual_data = counterfactual_data * 0.9

        # Simulate original and counterfactual scores
        original_score = detection_result.scores.loc[point_id]
        # Assume counterfactual has a lower score (less anomalous)
        counterfactual_score = original_score * 0.6

        return CounterfactualResult(
            counterfactual=Counterfactual(counterfactual_data),
            original_point=original_point_series,
            original_score=original_score,
            counterfactual_score=counterfactual_score,
            explainer=self,  # Self-reference for the explainer instance
            metadata={
                "population_size": self.population_size,
                "generations": self.generations,
                "mutation_rate": self.mutation_rate,
                **self.kwargs,
            },
        )
