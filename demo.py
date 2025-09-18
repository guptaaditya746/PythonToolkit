
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os 

# Import modules from ts_anom package
from ts_anom.core.pipeline import AnomalyDetectionPipeline, CounterfactualExplanationPipeline
from ts_anom.core.registry import FEATURIZER_REGISTRY, MODEL_REGISTRY, THRESHOLDER_REGISTRY, EXPLAINER_REGISTRY
from ts_anom.core.types import TimeSerie, AnomalyLabels, ExperimentConfig, DetectionResult, CounterfactualResult
from ts_anom.core.profiler import Profiler
from ts_anom.core.repository import Repository
from ts_anom.core.utils import set_random_seed
from ts_anom.viz.plots import plot_time_series, plot_anomaly_scores, plot_counterfactual

# Import component modules to register them
import ts_anom.features
import ts_anom.models
import ts_anom.thresholds
import ts_anom.explain

# --- Configuration ---
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
set_random_seed(42)
profiler = Profiler()
repository = Repository(base_dir=ARTIFACTS_DIR)

# --- 1. Synthetic Data Generation Function ---
def generate_synthetic_data(n_points: int = 500, anomaly_indices: list = None, anomaly_magnitudes: list = None) -> (TimeSerie, AnomalyLabels):
    """
    Generates a synthetic time series with optional injected anomalies.
    """
    time_index = pd.date_range(start='2023-01-01', periods=n_points, freq='h')

    trend = np.linspace(0, 10, n_points)
    seasonality = 2 * np.sin(np.linspace(0, 20 * np.pi, n_points))
    noise = np.random.normal(0, 0.5, n_points)

    data = trend + seasonality + noise
    df = pd.DataFrame(data, index=time_index, columns=['value'])

    true_labels = pd.Series(0, index=time_index, dtype=int)

    if anomaly_indices and anomaly_magnitudes:
        for idx, mag in zip(anomaly_indices, anomaly_magnitudes):
            if 0 <= idx < n_points:
                df.loc[time_index[idx], 'value'] += mag
                true_labels.loc[time_index[idx]] = 1
    
    print(f"Generated synthetic time series of {n_points} points with {true_labels.sum()} anomalies.")
    return df, true_labels

# --- Main Execution ---
if __name__ == "__main__":
    print("Starting ts_anom demo.py script...")

    # --- Data Generation ---
    profiler.start("data_generation")
    synthetic_df, true_anomaly_labels = generate_synthetic_data(
        n_points=500,
        anomaly_indices=[100, 250, 400],
        anomaly_magnitudes=[10, -12, 15]
    )
    profiler.stop("data_generation")

    # Save initial data plot
    plot_time_series(synthetic_df, true_anomaly_labels, title='Synthetic Time Series with True Anomalies')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'synthetic_data_with_true_anomalies.png'))
    plt.close()
    print(f"Saved synthetic data plot to {os.path.join(ARTIFACTS_DIR, 'synthetic_data_with_true_anomalies.png')}")

    # --- Anomaly Detection Pipeline ---
    print("\n--- Running Anomaly Detection Pipeline ---")
    profiler.start("anomaly_detection_pipeline")

    # Define experiment configuration
    exp_cfg: ExperimentConfig = {
        "featurizer_name": "rolling_stats",
        "featurizer_config": {"window_size": 10, "stats": ["mean", "std"]},
        "model_name": "iso_forest",
        "model_config": {"random_state": 42, "contamination": 0.02},
        "thresholder_name": "quantile",
        "thresholder_config": {"quantile": 0.98},
    }

    print(f"Available featurizers: {list(FEATURIZER_REGISTRY._registry.keys())}")

    detection_pipeline = AnomalyDetectionPipeline(
        featurizer_name=exp_cfg["featurizer_name"],
        featurizer_config=exp_cfg["featurizer_config"],
        model_name=exp_cfg["model_name"],
        model_config=exp_cfg["model_config"],
        thresholder_name=exp_cfg["thresholder_name"],
        thresholder_config=exp_cfg["thresholder_config"],
    )

    det_res = detection_pipeline.run_detection(synthetic_df, exp_cfg)
    profiler.stop("anomaly_detection_pipeline")

    print(f"Anomaly Detection Results:")
    print(f"  Detected {det_res.labels.sum()} anomalies.")
    print(f"  Threshold: {det_res.threshold:.4f}")

    # Save detection results plots
    plot_time_series(synthetic_df, det_res.labels, title='Synthetic Time Series with Detected Anomalies')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'synthetic_data_with_detected_anomalies.png'))
    plt.close()
    print(f"Saved detected anomalies plot to {os.path.join(ARTIFACTS_DIR, 'synthetic_data_with_detected_anomalies.png')}")

    plot_anomaly_scores(det_res.scores, det_res.threshold, title='Anomaly Scores with Threshold')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'anomaly_scores_with_threshold.png'))
    plt.close()
    print(f"Saved anomaly scores plot to {os.path.join(ARTIFACTS_DIR, 'anomaly_scores_with_threshold.png')}")

    # --- Counterfactual Explanation Pipeline ---
    print("\n--- Running Counterfactual Explanation Pipeline ---")
    profiler.start("counterfactual_explanation_pipeline")

    # Select an anomalous point to explain (e.g., the first detected anomaly)
    anomalous_points = synthetic_df[det_res.labels == 1]
    if not anomalous_points.empty:
        point_to_explain_id = anomalous_points.index[0]
        print(f"Explaining anomalous point at index: {point_to_explain_id}")

        cf_exp_cfg: ExperimentConfig = {
            "explainer_name": "ts_interpret_adapter",
            "explainer_config": {}, # No specific config for dummy adapter
        }

        cf_pipeline = CounterfactualExplanationPipeline(
            featurizer_name=exp_cfg["featurizer_name"],
            featurizer_config=exp_cfg["featurizer_config"],
            model_name=exp_cfg["model_name"],
            model_config=exp_cfg["model_config"],
            thresholder_name=exp_cfg["thresholder_name"],
            thresholder_config=exp_cfg["thresholder_config"],
            explainer_name=cf_exp_cfg["explainer_name"],
            explainer_config=cf_exp_cfg["explainer_config"],
        )

        cf_res = cf_pipeline.run_counterfactual(synthetic_df, det_res, point_to_explain_id, cf_exp_cfg)
        profiler.stop("counterfactual_explanation_pipeline")

        print(f"Counterfactual Explanation Results for point {point_to_explain_id}:")
        print(f"  Original Score: {cf_res.original_score:.4f}")
        print(f"  Counterfactual Score: {cf_res.counterfactual_score:.4f}")

        # Save counterfactual plot
        plot_counterfactual(cf_res, title=f'Counterfactual for Anomaly at {point_to_explain_id}')
        plt.savefig(os.path.join(ARTIFACTS_DIR, f'counterfactual_for_{point_to_explain_id.strftime("%Y%m%d%H%M%S")}.png'))
        plt.close()
        print(f"Saved counterfactual plot to {os.path.join(ARTIFACTS_DIR, f'counterfactual_for_{point_to_explain_id.strftime("%Y%m%d%H%M%S")}.png')}")
    else:
        print("No anomalies detected, skipping counterfactual explanation.")

    # --- Profiling Report ---
    print("\n--- Profiling Report ---")
    print(profiler.get_report())

    # --- Artifact Saving and Loading ---
    print("\n--- Artifact Saving and Loading ---")
    profiler.start("artifact_management")

    # Save detection results
    repository.save(det_res, "detection_results_demo")
    print(f"Detection results saved to {os.path.join(ARTIFACTS_DIR, 'detection_results_demo.pkl')}")

    # Load detection results
    loaded_det_res = repository.load("detection_results_demo")
    print(f"Detection results loaded from {os.path.join(ARTIFACTS_DIR, 'detection_results_demo.pkl')}")
    print(f"  Loaded Threshold: {loaded_det_res.threshold:.4f}")

    if not anomalous_points.empty:
        # Save counterfactual results
        repository.save(cf_res, "counterfactual_results_demo")
        print(f"Counterfactual results saved to {os.path.join(ARTIFACTS_DIR, 'counterfactual_results_demo.pkl')}")

        # Load counterfactual results
        loaded_cf_res = repository.load("counterfactual_results_demo")
        print(f"Counterfactual results loaded from {os.path.join(ARTIFACTS_DIR, 'counterfactual_results_demo.pkl')}")
        print(f"  Loaded Counterfactual Score: {loaded_cf_res.counterfactual_score:.4f}")
    
    profiler.stop("artifact_management")
    print("\n--- Final Profiling Report (with artifact management) ---")
    print(profiler.get_report())

    print("\ndemo.py script finished.")
