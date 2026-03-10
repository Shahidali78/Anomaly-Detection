from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "Dataset" / "train"
TEST_DIR = ROOT / "Dataset" / "test"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "artifacts"


def load_numeric_csv(file_path: Path, max_rows: int = 0) -> pd.DataFrame:
    frame = pd.read_csv(file_path, nrows=None if max_rows <= 0 else max_rows)
    numeric = frame.select_dtypes(include=[np.number]).fillna(0.0)
    if numeric.empty:
        raise ValueError(f"No numeric columns found in {file_path}")
    return numeric


def load_training_data(max_rows_per_file: int) -> tuple[pd.DataFrame, list[str]]:
    train_files = sorted(TRAIN_DIR.glob("normal*.csv"))
    if not train_files:
        raise FileNotFoundError(f"No training files found in {TRAIN_DIR}")
    frames = [load_numeric_csv(path, max_rows_per_file) for path in train_files]
    return pd.concat(frames, ignore_index=True), [path.name for path in train_files]


def load_test_data(max_rows_per_file: int) -> tuple[pd.DataFrame, np.ndarray, list[dict[str, object]]]:
    test_files = sorted(TEST_DIR.glob("*.csv"))
    if not test_files:
        raise FileNotFoundError(f"No test files found in {TEST_DIR}")

    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    file_summaries: list[dict[str, object]] = []

    for path in test_files:
        frame = load_numeric_csv(path, max_rows_per_file)
        label = 0 if "normal" in path.stem.lower() else 1
        frames.append(frame)
        labels.append(np.full(len(frame), label, dtype=int))
        file_summaries.append(
            {
                "file": path.name,
                "rows": int(len(frame)),
                "ground_truth": "normal" if label == 0 else "anomalous",
            }
        )

    return pd.concat(frames, ignore_index=True), np.concatenate(labels), file_summaries


def build_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    report = classification_report(y_true, y_pred, target_names=["normal", "anomaly"], output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred).tolist()
    return {"classification_report": report, "confusion_matrix": matrix}


def parse_contamination_grid(value: str) -> list[float]:
    grid = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    valid_grid = [item for item in grid if 0.0 < item < 1.0]
    if not valid_grid:
        raise ValueError("Contamination grid must contain values between 0 and 1.")
    return valid_grid


def select_features(train_df: pd.DataFrame, other_df: pd.DataFrame, variance_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    selector = VarianceThreshold(threshold=variance_threshold)
    selector.fit(train_df)
    kept_mask = selector.get_support()
    kept_features = train_df.columns[kept_mask].tolist()
    dropped_features = train_df.columns[~kept_mask].tolist()
    if not kept_features:
        raise ValueError("Feature selection removed every feature. Lower --variance-threshold.")
    return train_df[kept_features].copy(), other_df[kept_features].copy(), kept_features, dropped_features


def tune_threshold(anomaly_scores: np.ndarray, labels: np.ndarray, contamination_grid: list[float]) -> tuple[float, float, list[dict[str, float]]]:
    best_threshold = None
    best_f1 = -1.0
    trial_results: list[dict[str, float]] = []

    for contamination in contamination_grid:
        threshold = float(np.quantile(anomaly_scores, 1.0 - contamination))
        predictions = (anomaly_scores >= threshold).astype(int)
        f1 = float(f1_score(labels, predictions, zero_division=0))
        precision = float(precision_score(labels, predictions, zero_division=0))
        recall = float(recall_score(labels, predictions, zero_division=0))
        trial_results.append(
            {
                "contamination": contamination,
                "threshold": threshold,
                "f1": f1,
                "precision": precision,
                "recall": recall,
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    assert best_threshold is not None
    return best_threshold, best_f1, trial_results


def split_normal_train_data(train_df: pd.DataFrame, validation_size: float, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < validation_size < 0.5:
        raise ValueError("--validation-size must be between 0 and 0.5.")
    train_part, validation_part = train_test_split(
        train_df,
        test_size=validation_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_part.reset_index(drop=True), validation_part.reset_index(drop=True)


def make_synthetic_anomalies(validation_df: pd.DataFrame, ratio: float, noise_scale: float, random_state: int) -> pd.DataFrame:
    if ratio <= 0:
        raise ValueError("--synthetic-anomaly-ratio must be greater than 0.")
    if noise_scale <= 0:
        raise ValueError("--synthetic-noise-scale must be greater than 0.")

    rng = np.random.default_rng(random_state)
    count = max(1, int(len(validation_df) * ratio))
    sampled = validation_df.sample(n=count, replace=True, random_state=random_state).reset_index(drop=True)
    synthetic = sampled.copy()

    for column in synthetic.columns:
        values = synthetic[column].to_numpy(copy=True)
        rng.shuffle(values)
        synthetic[column] = values

    validation_std = validation_df.std(ddof=0).replace(0, 1.0).to_numpy()
    noise = rng.normal(loc=0.0, scale=noise_scale * validation_std, size=synthetic.shape)
    return pd.DataFrame(synthetic.to_numpy(dtype=float) + noise, columns=synthetic.columns)


def train_model(
    max_train_rows_per_file: int,
    variance_threshold: float,
    validation_size: float,
    synthetic_anomaly_ratio: float,
    synthetic_noise_scale: float,
    contamination: float,
    contamination_grid: str,
    tune_contamination: bool,
    n_estimators: int,
    n_jobs: int,
    random_state: int,
) -> tuple[dict[str, object], dict[str, object]]:
    MODEL_DIR.mkdir(exist_ok=True)

    train_df, train_files = load_training_data(max_train_rows_per_file)
    fit_train_df, validation_normal_df = split_normal_train_data(train_df, validation_size, random_state)
    fit_train_df, validation_normal_df, kept_features, dropped_features = select_features(
        fit_train_df,
        validation_normal_df,
        variance_threshold,
    )

    scaler = StandardScaler()
    fit_train_scaled = scaler.fit_transform(fit_train_df)
    validation_normal_scaled = scaler.transform(validation_normal_df)

    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(fit_train_scaled)

    threshold: float
    best_f1 = None
    tuning_results: list[dict[str, float]] = []
    selected_contamination = contamination

    if tune_contamination:
        synthetic_validation_df = make_synthetic_anomalies(
            validation_normal_df,
            ratio=synthetic_anomaly_ratio,
            noise_scale=synthetic_noise_scale,
            random_state=random_state,
        )
        synthetic_validation_scaled = scaler.transform(synthetic_validation_df)
        validation_scores_normal = -model.score_samples(validation_normal_scaled)
        validation_scores_anomaly = -model.score_samples(synthetic_validation_scaled)
        validation_scores = np.concatenate([validation_scores_normal, validation_scores_anomaly])
        validation_labels = np.concatenate(
            [np.zeros(len(validation_scores_normal), dtype=int), np.ones(len(validation_scores_anomaly), dtype=int)]
        )
        threshold, best_f1, tuning_results = tune_threshold(
            validation_scores,
            validation_labels,
            parse_contamination_grid(contamination_grid),
        )
        for trial in tuning_results:
            if trial["threshold"] == threshold:
                selected_contamination = trial["contamination"]
                break
    else:
        fit_scores = -model.score_samples(fit_train_scaled)
        threshold = float(np.quantile(fit_scores, 1.0 - contamination))

    artifacts = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "features": kept_features,
        "dropped_features": dropped_features,
        "threshold": float(threshold),
        "contamination": float(selected_contamination),
        "train_files": train_files,
        "train_rows": int(len(train_df)),
        "fit_train_rows": int(len(fit_train_df)),
        "validation_normal_rows": int(len(validation_normal_df)),
        "validation_strategy": {
            "type": "holdout-normal-plus-synthetic-anomalies",
            "validation_size": validation_size,
            "synthetic_anomaly_ratio": synthetic_anomaly_ratio,
            "synthetic_noise_scale": synthetic_noise_scale,
        },
        "tuning_results": tuning_results,
        "best_f1_from_tuning": best_f1,
        "model_params": {
            "contamination": contamination,
            "n_estimators": n_estimators,
            "n_jobs": n_jobs,
            "random_state": random_state,
        },
    }

    return {"artifacts": artifacts, "model": model}, artifacts


def save_model_payload(model_payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(model_payload, handle)


def load_model_payload(source: Path) -> dict[str, object]:
    with source.open("rb") as handle:
        return pickle.load(handle)


def restore_model(model_payload: dict[str, object]) -> tuple[IsolationForest, dict[str, object]]:
    return model_payload["model"], model_payload["artifacts"]


def evaluate_model(
    model: IsolationForest,
    artifacts: dict[str, object],
    test_rows_per_file: int,
    plot_points: int,
) -> dict[str, object]:
    RESULTS_DIR.mkdir(exist_ok=True)

    test_df, test_labels, test_file_summaries = load_test_data(test_rows_per_file)
    test_df = test_df[artifacts["features"]].copy()

    scaler = StandardScaler()
    scaler.mean_ = np.array(artifacts["mean"], dtype=float)
    scaler.scale_ = np.array(artifacts["scale"], dtype=float)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(artifacts["features"])
    scaler.feature_names_in_ = np.array(artifacts["features"], dtype=object)

    test_scaled = scaler.transform(test_df)
    anomaly_scores = -model.score_samples(test_scaled)
    threshold = float(artifacts["threshold"])
    anomaly_predictions = (anomaly_scores >= threshold).astype(int)
    roc_auc = float(roc_auc_score(test_labels, anomaly_scores))
    metrics = build_report(test_labels, anomaly_predictions)

    offset = 0
    for summary in test_file_summaries:
        rows = int(summary["rows"])
        file_scores = anomaly_scores[offset : offset + rows]
        file_predictions = anomaly_predictions[offset : offset + rows]
        summary["predicted_anomaly_rate"] = float(file_predictions.mean())
        summary["mean_score"] = float(file_scores.mean())
        summary["max_score"] = float(file_scores.max())
        offset += rows

    payload = {
        "train_files": artifacts["train_files"],
        "train_rows": artifacts["train_rows"],
        "fit_train_rows": artifacts["fit_train_rows"],
        "validation_normal_rows": artifacts["validation_normal_rows"],
        "test_rows": int(len(test_df)),
        "features": artifacts["features"],
        "dropped_features": artifacts["dropped_features"],
        "contamination": artifacts["contamination"],
        "threshold": threshold,
        "roc_auc": roc_auc,
        "best_f1_from_tuning": artifacts["best_f1_from_tuning"],
        "tuning_results": artifacts["tuning_results"],
        "validation_strategy": artifacts["validation_strategy"],
        "metrics": metrics,
        "test_files": test_file_summaries,
    }

    (RESULTS_DIR / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    scored_test = test_df.copy()
    scored_test["label"] = test_labels
    scored_test["predicted_anomaly"] = anomaly_predictions
    scored_test["anomaly_score"] = anomaly_scores
    scored_test.to_csv(RESULTS_DIR / "scored_test_data.csv", index=False)

    plot_count = min(plot_points, len(anomaly_scores))
    plt.figure(figsize=(14, 5))
    plt.plot(anomaly_scores[:plot_count], linewidth=1, label="anomaly score")
    plt.axhline(threshold, color="red", linestyle="--", label="threshold")
    plt.title("Anomaly Scores")
    plt.xlabel("Sample Index")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "anomaly_scores.png", dpi=150)
    plt.close()

    return payload
