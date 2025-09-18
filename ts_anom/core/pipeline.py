
from typing import Any, Dict, Optional

import pandas as pd

from ts_anom.core.registry import FEATURIZER_REGISTRY, MODEL_REGISTRY, THRESHOLDER_REGISTRY, EXPLAINER_REGISTRY
from ts_anom.core.types import AnomalyLabels, DetectionResult, ExperimentConfig, TimeSerie, CounterfactualResult


class AnomalyDetectionPipeline:
    """
    A facade API for the anomaly detection pipeline.
    """

    def __init__(
        self,
        featurizer_name: str,
        model_name: str,
        thresholder_name: str,
        featurizer_config: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        thresholder_config: Optional[Dict[str, Any]] = None,
    ):
        self.featurizer_name = featurizer_name
        self.model_name = model_name
        self.thresholder_name = thresholder_name
        self.featurizer_config = featurizer_config or {}
        self.model_config = model_config or {}
        self.thresholder_config = thresholder_config or {}

        self.featurizer = FEATURIZER_REGISTRY.get(featurizer_name)(
            **self.featurizer_config
        )
        self.model = MODEL_REGISTRY.get(model_name)(**self.model_config)
        self.thresholder = THRESHOLDER_REGISTRY.get(thresholder_name)(
            **self.thresholder_config
        )

    def run_detection(self, df: TimeSerie, exp_cfg: ExperimentConfig) -> DetectionResult:
        """
        Runs the anomaly detection pipeline.

        Args:
            df (TimeSerie): The input time series data.
            exp_cfg (ExperimentConfig): The experiment configuration.

        Returns:
            DetectionResult: The results of the anomaly detection.
        """
        # Featurization
        features = self.featurizer.transform(df)

        # Anomaly Detection
        self.model.fit(features)
        scores = self.model.predict(features)

        # Threshold Calibration
        threshold = self.thresholder.find_threshold(scores)
        labels = (scores > threshold).astype(int)

        return DetectionResult(
            scores=scores,
            labels=AnomalyLabels(labels, index=df.index),
            threshold=threshold,
            model=self.model,
            featurizer=self.featurizer,
            metadata=exp_cfg,
        )


class CounterfactualExplanationPipeline(AnomalyDetectionPipeline):
    """
    A facade API for the counterfactual explanation pipeline.
    """

    def __init__(
        self,
        featurizer_name: str,
        model_name: str,
        thresholder_name: str,
        explainer_name: str,
        featurizer_config: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        thresholder_config: Optional[Dict[str, Any]] = None,
        explainer_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            featurizer_name,
            model_name,
            thresholder_name,
            featurizer_config,
            model_config,
            thresholder_config,
        )
        self.explainer_name = explainer_name
        self.explainer_config = explainer_config or {}

        self.explainer = EXPLAINER_REGISTRY.get(explainer_name)(
            **self.explainer_config
        )

    def run_counterfactual(
        self,
        df: TimeSerie,
        detection_result: DetectionResult,
        point_id: Any,
        cf_cfg: ExperimentConfig,
    ) -> CounterfactualResult:
        """
        Runs the counterfactual explanation pipeline.

        Args:
            df (TimeSerie): The original time series data.
            detection_result (DetectionResult): The results of the anomaly detection.
            point_id (Any): The identifier of the anomalous point to explain.
            cf_cfg (ExperimentConfig): The counterfactual explanation configuration.

        Returns:
            CounterfactualResult: The counterfactual explanation.
        """
        return self.explainer.explain(df, detection_result, point_id)
