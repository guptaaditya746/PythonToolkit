
from dataclasses import dataclass
from typing import Any, Dict, Union

import numpy as np
import pandas as pd

# Basic types
TimeSerie = Union[pd.DataFrame, pd.Series]
AnomalyScores = pd.Series
AnomalyLabels = pd.Series
Counterfactual = Union[pd.DataFrame, pd.Series]
ExperimentConfig = Dict[str, Any]


@dataclass
class DetectionResult:
    """
    Dataclass to store the results of the anomaly detection pipeline.
    """
    scores: AnomalyScores
    labels: AnomalyLabels
    threshold: float
    model: Any
    featurizer: Any
    metadata: Dict[str, Any]


@dataclass
class CounterfactualResult:
    """
    Dataclass to store the results of the counterfactual explanation.
    """
    counterfactual: Counterfactual
    original_point: TimeSerie
    original_score: float
    counterfactual_score: float
    explainer: Any
    metadata: Dict[str, Any]
