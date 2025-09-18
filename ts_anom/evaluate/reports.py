
from typing import Dict

from ts_anom.core.types import AnomalyLabels, AnomalyScores
from ts_anom.evaluate.metrics import adjusted_fscore, pr_auc, precision_recall_fscore, roc_auc


def generate_detection_report(
    true_labels: AnomalyLabels,
    anomaly_scores: AnomalyScores,
    predicted_labels: AnomalyLabels,
) -> Dict[str, float]:
    """
    Generates a comprehensive evaluation report for anomaly detection.

    Args:
        true_labels (AnomalyLabels): The ground truth anomaly labels.
        anomaly_scores (AnomalyScores): The raw anomaly scores from the model.
        predicted_labels (AnomalyLabels): The binary anomaly labels after thresholding.

    Returns:
        Dict[str, float]: A dictionary containing various evaluation metrics.
    """
    report = {}

    # Metrics based on predicted labels
    pr_f1 = precision_recall_fscore(true_labels, predicted_labels)
    report.update(pr_f1)
    report["adjusted_f1_score"] = adjusted_fscore(true_labels, predicted_labels)

    # Metrics based on anomaly scores
    report["roc_auc"] = roc_auc(true_labels, anomaly_scores)
    report["pr_auc"] = pr_auc(true_labels, anomaly_scores)

    return report
