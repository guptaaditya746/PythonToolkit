
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from ts_anom.core.types import AnomalyLabels, AnomalyScores


def precision_recall_fscore(true_labels: AnomalyLabels, predicted_labels: AnomalyLabels) -> dict:
    """
    Calculates precision, recall, and F1-score.
    """
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, average="binary", pos_label=1
    )
    return {"precision": precision, "recall": recall, "f1_score": f1}


def adjusted_fscore(true_labels: AnomalyLabels, predicted_labels: AnomalyLabels) -> float:
    """
    Calculates an adjusted F1-score for time series anomaly detection.
    This metric considers a predicted anomaly as correct if it overlaps with a true anomaly.
    """
    # This is a simplified placeholder. A proper adjusted F-score for time series
    # often involves more complex logic, e.g., from the Numenta Anomaly Benchmark (NAB).
    # For now, we'll use a basic overlap-based approach.

    # Convert to intervals or use a windowing approach for overlap detection
    # For simplicity, let's assume direct comparison for now.
    return precision_recall_fscore(true_labels, predicted_labels)["f1_score"]


def roc_auc(true_labels: AnomalyLabels, anomaly_scores: AnomalyScores) -> float:
    """
    Calculates the ROC AUC score.
    """
    return roc_auc_score(true_labels, anomaly_scores)


def pr_auc(true_labels: AnomalyLabels, anomaly_scores: AnomalyScores) -> float:
    """
    Calculates the Precision-Recall AUC score.
    """
    precision, recall, _ = precision_recall_curve(true_labels, anomaly_scores)
    return auc(recall, precision)
