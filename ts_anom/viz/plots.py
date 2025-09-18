
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ts_anom.core.types import AnomalyLabels, AnomalyScores, CounterfactualResult, TimeSerie


def plot_time_series(ts: TimeSerie, labels: Optional[AnomalyLabels] = None, title: str = "Time Series"):
    """
    Plots a time series with optional anomaly labels.
    """
    plt.figure(figsize=(12, 6))
    if isinstance(ts, pd.DataFrame):
        for col in ts.columns:
            plt.plot(ts.index, ts[col], label=col)
    else:
        plt.plot(ts.index, ts, label=ts.name or "Time Series")

    if labels is not None:
        anomalies = ts[labels == 1]
        if isinstance(anomalies, pd.DataFrame):
            for col in anomalies.columns:
                plt.scatter(anomalies.index, anomalies[col], color="red", label="Anomaly", marker="o")
        else:
            plt.scatter(anomalies.index, anomalies, color="red", label="Anomaly", marker="o")

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_anomaly_scores(scores: AnomalyScores, threshold: Optional[float] = None, title: str = "Anomaly Scores"):
    """
    Plots anomaly scores with an optional threshold.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(scores.index, scores, label="Anomaly Score")
    if threshold is not None:
        plt.axhline(y=threshold, color="red", linestyle="--", label="Threshold")
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_counterfactual(cf_result: CounterfactualResult, title: str = "Counterfactual Explanation"):
    """
    Plots the original anomalous point and its counterfactual explanation.
    """
    plt.figure(figsize=(12, 6))

    original_point = cf_result.original_point
    counterfactual = cf_result.counterfactual

    if isinstance(original_point, pd.DataFrame):
        for col in original_point.columns:
            plt.plot(original_point.index, original_point[col], label=f"Original ({col})", linestyle="-", marker="o")
            plt.plot(counterfactual.index, counterfactual[col], label=f"Counterfactual ({col})", linestyle="--", marker="x")
    else:
        plt.plot(original_point.index, original_point, label="Original", linestyle="-", marker="o")
        plt.plot(counterfactual.index, counterfactual, label="Counterfactual", linestyle="--", marker="x")

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()
