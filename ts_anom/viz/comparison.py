
from typing import List

import matplotlib.pyplot as plt

from ts_anom.core.types import CounterfactualResult, DetectionResult


def compare_anomaly_results(results: List[DetectionResult], title: str = "Anomaly Detection Comparison"):
    """
    Compares anomaly detection results from multiple DetectionResult objects.
    """
    num_results = len(results)
    fig, axes = plt.subplots(num_results, 1, figsize=(12, 5 * num_results), sharex=True)

    if num_results == 1:
        axes = [axes]

    for i, res in enumerate(results):
        ax = axes[i]
        ax.plot(res.scores.index, res.scores, label="Anomaly Score")
        ax.axhline(y=res.threshold, color="red", linestyle="--", label="Threshold")
        anomalies = res.scores[res.labels == 1]
        ax.scatter(anomalies.index, anomalies, color="red", label="Anomaly", marker="o")
        ax.set_title(f"Model: {res.model.__class__.__name__}, Thresholder: {res.thresholder.__class__.__name__}")
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(True)

    plt.xlabel("Time")
    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def compare_counterfactuals(results: List[CounterfactualResult], title: str = "Counterfactual Comparison"):
    """
    Compares multiple counterfactual explanations.
    """
    num_results = len(results)
    fig, axes = plt.subplots(num_results, 1, figsize=(12, 5 * num_results), sharex=True)

    if num_results == 1:
        axes = [axes]

    for i, cf_res in enumerate(results):
        ax = axes[i]
        original_point = cf_res.original_point
        counterfactual = cf_res.counterfactual

        if isinstance(original_point, pd.DataFrame):
            for col in original_point.columns:
                ax.plot(original_point.index, original_point[col], label=f"Original ({col})", linestyle="-", marker="o")
                ax.plot(counterfactual.index, counterfactual[col], label=f"Counterfactual ({col})", linestyle="--", marker="x")
        else:
            ax.plot(original_point.index, original_point, label="Original", linestyle="-", marker="o")
            ax.plot(counterfactual.index, counterfactual, label="Counterfactual", linestyle="--", marker="x")

        ax.set_title(f"Explainer: {cf_res.explainer.__class__.__name__} (Original Score: {cf_res.original_score:.2f}, CF Score: {cf_res.counterfactual_score:.2f})")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True)

    plt.xlabel("Time")
    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
