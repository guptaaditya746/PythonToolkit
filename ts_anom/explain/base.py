
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from ts_anom.core.types import CounterfactualResult, DetectionResult, TimeSerie


class BaseExplainer(ABC):
    """
    Abstract base class for all counterfactual explainers.
    """

    @abstractmethod
    def explain(
        self,
        original_ts: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
    ) -> CounterfactualResult:
        """
        Generate a counterfactual explanation for a given anomalous point.

        Args:
            original_ts (TimeSerie): The original time series.
            detection_result (DetectionResult): The result of the anomaly detection pipeline.
            point_id (Any): The identifier of the anomalous point to explain.

        Returns:
            CounterfactualResult: The counterfactual explanation.
        """
        raise NotImplementedError

    def __call__(
        self,
        original_ts: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
    ) -> CounterfactualResult:
        """
        Make the explainer callable.
        """
        return self.explain(original_ts, detection_result, point_id)
