
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import pandas as pd

from ts_anom.core.registry import (
    DATA_LOADER_REGISTRY,
    DATA_TRANSFORM_REGISTRY,
    EXPLAINER_REGISTRY,
    FEATURIZER_REGISTRY,
    MODEL_REGISTRY,
    THRESHOLDER_REGISTRY,
)
from ts_anom.core.types import (
    AnomalyLabels,
    AnomalyScores,
    CounterfactualResult,
    DetectionResult,
    TimeSerie,
)


class PipelineStep(ABC):
    """
    Abstract base class for a single step in the anomaly detection or explanation pipeline.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}

    @abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """
        Execute the pipeline step.
        """
        raise NotImplementedError


class DataLoaderStep(PipelineStep):
    """
    Pipeline step for loading data using a registered data loader.
    """

    def __init__(self, loader_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(loader_name, config)
        self.loader = DATA_LOADER_REGISTRY.get(loader_name)(**self.config)

    def run(self, filepath: str) -> TimeSerie:
        """
        Load data from the specified filepath.
        """
        return self.loader.load(filepath)


class DataTransformStep(PipelineStep):
    """
    Pipeline step for transforming data using a registered data transformer.
    """

    def __init__(self, transform_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(transform_name, config)
        self.transformer = DATA_TRANSFORM_REGISTRY.get(transform_name)(**self.config)

    def run(self, data: TimeSerie) -> TimeSerie:
        """
        Transform the input data.
        """
        return self.transformer.transform(data)


class FeaturizationStep(PipelineStep):
    """
    Pipeline step for applying a registered featurizer.
    """

    def __init__(self, featurizer_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(featurizer_name, config)
        self.featurizer = FEATURIZER_REGISTRY.get(featurizer_name)(**self.config)

    def run(self, ts: TimeSerie) -> pd.DataFrame:
        """
        Apply featurization to the time series.
        """
        return self.featurizer.transform(ts)


class ModelPredictionStep(PipelineStep):
    """
    Pipeline step for predicting anomaly scores using a registered model.
    """

    def __init__(self, model_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(model_name, config)
        self.model = MODEL_REGISTRY.get(model_name)(**self.config)

    def run(self, features: pd.DataFrame) -> AnomalyScores:
        """
        Fit the model and predict anomaly scores.
        """
        self.model.fit(features)  # Assuming fit is part of prediction for simplicity here
        return self.model.predict(features)


class ThresholdingStep(PipelineStep):
    """
    Pipeline step for applying a registered thresholder to get anomaly labels.
    """

    def __init__(self, thresholder_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(thresholder_name, config)
        self.thresholder = THRESHOLDER_REGISTRY.get(thresholder_name)(**self.config)

    def run(self, scores: AnomalyScores) -> AnomalyLabels:
        """
        Find the threshold and generate anomaly labels.
        """
        threshold = self.thresholder.find_threshold(scores)
        labels = (scores > threshold).astype(int)
        return AnomalyLabels(labels, index=scores.index)


class ExplainerStep(PipelineStep):
    """
    Pipeline step for generating counterfactual explanations using a registered explainer.
    """

    def __init__(self, explainer_name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(explainer_name, config)
        self.explainer = EXPLAINER_REGISTRY.get(explainer_name)(**self.config)

    def run(
        self,
        original_ts: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
    ) -> CounterfactualResult:
        """
        Generate a counterfactual explanation.
        """
        return self.explainer.explain(original_ts, detection_result, point_id)
