from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import MODEL_DIR, save_model_payload, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the anomaly detection model and save reusable artifacts.")
    parser.add_argument("--max-train-rows-per-file", type=int, default=120000)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--variance-threshold", type=float, default=1e-6)
    parser.add_argument("--tune-contamination", action="store_true")
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--synthetic-anomaly-ratio", type=float, default=1.0)
    parser.add_argument("--synthetic-noise-scale", type=float, default=0.8)
    parser.add_argument(
        "--contamination-grid",
        type=str,
        default="0.01,0.02,0.03,0.05,0.08,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.80",
    )
    parser.add_argument("--output", type=str, default=str(MODEL_DIR / "model.pkl"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    model_payload, artifacts = train_model(
        max_train_rows_per_file=args.max_train_rows_per_file,
        variance_threshold=args.variance_threshold,
        validation_size=args.validation_size,
        synthetic_anomaly_ratio=args.synthetic_anomaly_ratio,
        synthetic_noise_scale=args.synthetic_noise_scale,
        contamination=args.contamination,
        contamination_grid=args.contamination_grid,
        tune_contamination=args.tune_contamination,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
    )
    save_model_payload(model_payload, output_path)

    print(f"Training rows: {artifacts['train_rows']}")
    print(f"Fit train rows: {artifacts['fit_train_rows']}")
    print(f"Validation normal rows: {artifacts['validation_normal_rows']}")
    print(f"Selected features: {len(artifacts['features'])}")
    print(f"Dropped features: {len(artifacts['dropped_features'])}")
    print(f"Threshold: {artifacts['threshold']:.6f}")
    print(f"Saved model to: {output_path}")


if __name__ == "__main__":
    main()
