# Project Report

## Objective

Detect anomalous machine behavior from multivariate sensor CSV files using normal operating runs for training and mixed normal/fault runs for evaluation.

## Dataset

- Training data: `Dataset/train/normal*.csv`
- Test data: `Dataset/test/*.csv`
- Labels:
  - files containing `normal` are treated as normal
  - all other test files are treated as anomalous

The pipeline uses only numeric columns and fills missing values with `0.0`.

## Method

The final implementation uses an `IsolationForest` baseline.

Pipeline:

1. Load normal training runs.
2. Hold out part of the normal training set for validation.
3. Remove near-constant features with variance filtering.
4. Standardize features with `StandardScaler`.
5. Train `IsolationForest` on the remaining normal training data.
6. Create synthetic validation anomalies by shuffling feature values and adding noise.
7. Tune the anomaly threshold on validation data instead of the real test labels.
8. Evaluate on the test set and export metrics and scored rows.

## Validation Strategy

Threshold tuning is done with:

- normal validation holdout from training data
- synthetic anomalous validation samples
- contamination-grid search

This avoids tuning directly on the real test labels, which would leak evaluation information into model selection.

## Current Results

Verified local run:

```powershell
python train.py --max-train-rows-per-file 20000 --tune-contamination
python evaluate.py --plot-points 1000
```

Observed metrics:

- ROC-AUC: `0.9259`
- tuned threshold: `0.554792`
- selected features: `49`
- dropped features: `7`

Generated outputs:

- `results/summary.json`
- `results/scored_test_data.csv`
- `results/anomaly_scores.png`
- `artifacts/model.pkl`

## Strengths

- Clean train/evaluate split
- Reproducible command-line workflow
- Validation-based threshold tuning
- Works directly on the local machine dataset

## Limitations

- `IsolationForest` is a strong baseline, but still a simple model
- synthetic anomalies may not fully match real fault behavior
- labeling is file-level, not manually annotated per timestamp
- current feature engineering is minimal

## Suggested Next Improvements

1. Add richer feature engineering such as rolling statistics and deltas.
2. Compare multiple detectors, for example `OneClassSVM`, `LocalOutlierFactor`, or an autoencoder.
3. Add time-aware validation instead of purely random row splitting.
4. Add a small experiment table to compare hyperparameters and models.
5. If needed for presentation, add a notebook only for visualization, not for the main pipeline.
