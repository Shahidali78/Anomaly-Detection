# Machine Anomaly Detection

An anomaly detection project for multivariate machine sensor data using normal operating runs for training and mixed normal/fault runs for evaluation.

## Overview

This project builds a practical unsupervised anomaly detection pipeline on top of an industrial-style CSV dataset.

The final solution uses:

- `IsolationForest` for anomaly detection
- variance-based feature filtering
- standardization with `StandardScaler`
- validation-based threshold tuning with synthetic anomalies

The codebase is structured as a small reusable pipeline rather than a notebook-only experiment.

## Project Structure

- `train.py`: trains the model and saves artifacts
- `evaluate.py`: evaluates a saved model on the test set
- `run_anomaly_detection.py`: one-command train + evaluate wrapper
- `pipeline.py`: shared data, training, tuning, and evaluation logic
- `project_report.md`: short methodology and results summary
- `Dataset/train`: normal training CSV files
- `Dataset/test`: normal and anomalous test CSV files
- `artifacts/`: saved trained model
- `results/`: generated evaluation outputs

## Dataset Assumptions

- Training files are normal runs: `Dataset/train/normal*.csv`
- Test files containing `normal` are treated as normal
- All other test files are treated as anomalous
- Only numeric columns are used
- Missing numeric values are filled with `0.0`

## Method

The pipeline works as follows:

1. Load normal training data from CSV files.
2. Split training data into fit and validation-normal subsets.
3. Remove near-constant features.
4. Scale the selected features.
5. Train `IsolationForest` on normal training data only.
6. Generate synthetic anomalous validation samples by shuffling feature values and adding noise.
7. Tune the anomaly threshold on validation data.
8. Evaluate on the real test set and export results.

## Installation

```powershell
pip install -r requirements.txt
```

## Usage

Train the model:

```powershell
python train.py --tune-contamination
```

Evaluate a saved model:

```powershell
python evaluate.py
```

Run the full pipeline in one command:

```powershell
python run_anomaly_detection.py --tune-contamination
```

Example with reduced training rows for quicker testing:

```powershell
python train.py --max-train-rows-per-file 20000 --tune-contamination
python evaluate.py --plot-points 1000
```

## Outputs

After evaluation, the project writes:

- `artifacts/model.pkl`: trained model and preprocessing metadata
- `results/summary.json`: metrics, threshold, selected features, and per-file anomaly rates
- `results/scored_test_data.csv`: row-level predictions and scores
- `results/anomaly_scores.png`: anomaly-score plot

## Current Verified Result

A verified local run produced:

- ROC-AUC: `0.9259`
- selected features: `49`
- dropped features: `7`
- tuned threshold: `0.554792`

Exact details are recorded in `results/summary.json` and summarized in `project_report.md`.

## Notes

- Threshold tuning uses validation data, not real test labels.
- This is a solid baseline, but not the final ceiling for the dataset.
- The next useful improvements are better feature engineering and model comparison.
