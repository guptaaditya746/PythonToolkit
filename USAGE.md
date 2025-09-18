# `ts_anom`: Time Series Anomaly Detection and Explanation

`ts_anom` is a Python framework for detecting anomalies in time series data and providing counterfactual explanations for why a point is considered anomalous. It is designed to be modular and extensible, allowing users to easily combine different featurization methods, anomaly detection models, and explanation techniques.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd ts_anomaly
    ```

2.  It is recommended to create a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  Install the required dependencies and the package itself (assuming a `requirements.txt` file exists):
    ```bash
    pip install -r requirements.txt
    pip install .
    ```

## Quickstart

The `demo.py` script provides a complete end-to-end example using synthetically generated data. It demonstrates the main functionalities of the library, including:
-   Data generation.
-   Running the anomaly detection pipeline.
-   Running the counterfactual explanation pipeline.
-   Saving results and plots.

To run the demo, simply execute:
```bash
python demo.py
```
This will create an `artifacts` directory containing plots and saved results (`.pkl` files).

## Using Your Own Data

This guide will walk you through using the `ts_anom` library on your own time series dataset.

### 1. Data Loading

The first step is to load your data into a pandas `DataFrame` or `Series`. The time series **must** have a `DatetimeIndex`.

#### Loading from a CSV file

If your data is in a CSV file with a time column and a value column, you can load it as follows.

```python
import pandas as pd

# Assuming 'timestamp' is the time column and 'value' is the data column
filepath = 'path/to/your/data.csv'
df = pd.read_csv(filepath, parse_dates=['timestamp'], index_col='timestamp')

# Ensure the DataFrame has a single column for univariate analysis
# or select the column you want to analyze.
ts_data = df[['value']]
```

#### Loading from a Pickle (`.pkl`) file

If your data is a pickled pandas object, you can load it directly.

```python
import pandas as pd

filepath = 'path/to/your/data.pkl'
ts_data = pd.read_pickle(filepath)

# Ensure it's a DataFrame or Series with a DatetimeIndex
if not isinstance(ts_data.index, pd.DatetimeIndex):
    raise ValueError("Data must have a DatetimeIndex.")
```

### 2. Configuring the Pipeline

The behavior of the detection and explanation pipelines is controlled by a configuration dictionary. This allows you to easily swap components.

Here is an example configuration:

```python
exp_cfg = {
    "featurizer_name": "rolling_stats",
    "featurizer_config": {"window_size": 24, "stats": ["mean", "std"]},
    "model_name": "iso_forest",
    "model_config": {"random_state": 42, "contamination": "auto"},
    "thresholder_name": "quantile",
    "thresholder_config": {"quantile": 0.99},
}
```

You can choose from the following registered components:

*   **Featurizers** (`featurizer_name`):
    *   `rolling_stats`: Calculates rolling window statistics (e.g., mean, std).
    *   `stl_residuals`: Uses STL decomposition to extract the residual component.
    *   `fft_summary`: Extracts summary statistics from the Fast Fourier Transform.
    *   `lag_features`: Creates lagged versions of the time series.

*   **Models** (`model_name`):
    *   `iso_forest`: Isolation Forest.
    *   `lof`: Local Outlier Factor.
    *   `ocsvm`: One-Class SVM.
    *   `hbos`: Histogram-based Outlier Score.
    *   `ecod`: Unsupervised Outlier Detection using ECOD.

*   **Thresholders** (`thresholder_name`):
    *   `quantile`: Sets the threshold at a specific quantile of the anomaly scores.
    *   (Other thresholders like `sigma` or `top_k` can be easily added to `ts_anom/thresholds`)

*   **Explainers** (`explainer_name` in a separate config):
    *   `ts_interpret_adapter`: (Mock) Adapter for the `ts_interpret` library.
    *   `evo_blackbox`: Uses an evolutionary search to find a counterfactual.
    *   `surrogate`: Uses a simpler, interpretable surrogate model to find a counterfactual.

### 3. Running the Pipelines

Below is a complete script template you can adapt to run the full workflow on your custom data.

Create a file named `run_custom.py` and paste the following code. Make sure to adjust `DATA_FILEPATH` and the pipeline configuration (`exp_cfg`) to fit your needs.

```python
# run_custom.py

import pandas as pd
import matplotlib.pyplot as plt
import os

# Import modules from ts_anom package
from ts_anom.core.pipeline import AnomalyDetectionPipeline, CounterfactualExplanationPipeline
from ts_anom.core.profiler import Profiler
from ts_anom.core.repository import Repository
from ts_anom.core.utils import set_random_seed
from ts_anom.viz.plots import plot_time_series, plot_anomaly_scores, plot_counterfactual

# Import component modules to register them
import ts_anom.features
import ts_anom.models
import ts_anom.thresholds
import ts_anom.explain

# --- 1. Configuration ---
ARTIFACTS_DIR = "my_experiment_artifacts"
DATA_FILEPATH = "path/to/your/data.csv"  # <-- CHANGE THIS
TIMESTAMP_COLUMN = "timestamp"           # <-- CHANGE THIS (for CSVs)
VALUE_COLUMN = "value"                   # <-- CHANGE THIS

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
set_random_seed(42)
profiler = Profiler()
repository = Repository(base_dir=ARTIFACTS_DIR)

def load_custom_data(filepath: str, time_col: str, val_col: str) -> pd.DataFrame:
    """Loads and prepares custom time series data."""
    print(f"Loading data from {filepath}...")
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, parse_dates=[time_col], index_col=time_col)
    elif filepath.endswith('.pkl'):
        df = pd.read_pickle(filepath)
    else:
        raise ValueError("Unsupported file format. Please use .csv or .pkl")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Data index must be a DatetimeIndex.")

    ts_data = df[[val_col]]
    print(f"Loaded {len(ts_data)} data points.")
    return ts_data

# --- Main Execution ---
if __name__ == "__main__":
    print("Starting custom data anomaly detection script...")

    # --- 2. Data Loading ---
    profiler.start("data_loading")
    try:
        my_ts_data = load_custom_data(DATA_FILEPATH, TIMESTAMP_COLUMN, VALUE_COLUMN)
    except (FileNotFoundError, ValueError, TypeError, KeyError) as e:
        print(f"Error loading data: {e}")
        print("Please update DATA_FILEPATH and column name variables at the top of the script.")
        exit()
    profiler.stop("data_loading")

    # --- 3. Anomaly Detection Pipeline ---
    print("\n--- Running Anomaly Detection Pipeline ---")
    profiler.start("anomaly_detection_pipeline")

    exp_cfg = {
        "featurizer_name": "rolling_stats",
        "featurizer_config": {"window_size": 24, "stats": ["mean", "std"]},
        "model_name": "iso_forest",
        "model_config": {"random_state": 42, "contamination": "auto"},
        "thresholder_name": "quantile",
        "thresholder_config": {"quantile": 0.99},
    }

    detection_pipeline = AnomalyDetectionPipeline(**exp_cfg)
    det_res = detection_pipeline.run_detection(my_ts_data, exp_cfg)
    profiler.stop("anomaly_detection_pipeline")

    print(f"Anomaly Detection Results: Detected {det_res.labels.sum()} anomalies.")

    plot_time_series(my_ts_data, det_res.labels, title='Time Series with Detected Anomalies')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'detected_anomalies.png'))
    plt.close()

    plot_anomaly_scores(det_res.scores, det_res.threshold, title='Anomaly Scores with Threshold')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'anomaly_scores.png'))
    plt.close()
    print(f"Saved plots to '{ARTIFACTS_DIR}' directory.")

    # --- 4. Counterfactual Explanation Pipeline ---
    print("\n--- Running Counterfactual Explanation Pipeline ---")
    anomalous_points = my_ts_data[det_res.labels == 1]

    if not anomalous_points.empty:
        profiler.start("counterfactual_explanation_pipeline")
        point_to_explain_id = anomalous_points.index[0]
        print(f"Explaining the first detected anomaly at: {point_to_explain_id}")

        cf_exp_cfg = {"explainer_name": "evo_blackbox", "explainer_config": {}}
        cf_pipeline = CounterfactualExplanationPipeline(**exp_cfg, **cf_exp_cfg)
        cf_res = cf_pipeline.run_counterfactual(my_ts_data, det_res, point_to_explain_id, cf_exp_cfg)
        profiler.stop("counterfactual_explanation_pipeline")

        print(f"Counterfactual Results: Original Score={cf_res.original_score:.4f}, CF Score={cf_res.counterfactual_score:.4f}")

        plot_counterfactual(cf_res, title=f'Counterfactual for Anomaly at {point_to_explain_id}')
        filename = f'counterfactual_{point_to_explain_id.strftime("%Y%m%d%H%M%S")}.png'
        plt.savefig(os.path.join(ARTIFACTS_DIR, filename))
        plt.close()
        print(f"Saved counterfactual plot to '{ARTIFACTS_DIR}'.")
        repository.save(cf_res, "counterfactual_results")
    else:
        print("No anomalies detected, skipping counterfactual explanation.")

    # --- 5. Save Artifacts and Report ---
    repository.save(det_res, "detection_results")
    print("\nSaved detection and counterfactual results to .pkl files in 'my_experiment_artifacts'.")
    print("\n--- Profiling Report ---")
    print(profiler.get_report())
    print("\nScript finished.")
```

### How to Run the Custom Script

1.  Save the code above as `run_custom.py` in the root of the project.
2.  **Modify the configuration variables** at the top of the script:
    *   `DATA_FILEPATH`: Set this to the path of your `.csv` or `.pkl` file.
    *   `TIMESTAMP_COLUMN`: The name of the column containing timestamps (for CSVs).
    *   `VALUE_COLUMN`: The name of the column containing the time series values.
3.  Optionally, change the `exp_cfg` dictionary to experiment with different components and parameters.
4.  Run the script from your terminal:
    ```bash
    python run_custom.py
    ```

The script will create a directory named `my_experiment_artifacts` containing the output plots and pickled result objects (`detection_results.pkl`, `counterfactual_results.pkl`).alo