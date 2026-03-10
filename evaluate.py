from __future__ import annotations

import argparse
from pathlib import Path

from pipeline import MODEL_DIR, RESULTS_DIR, evaluate_model, load_model_payload, restore_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved anomaly detection model on the test set.")
    parser.add_argument("--model-path", type=str, default=str(MODEL_DIR / "model.pkl"))
    parser.add_argument("--test-rows-per-file", type=int, default=0, help="0 means use all test rows.")
    parser.add_argument("--plot-points", type=int, default=5000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_payload = load_model_payload(Path(args.model_path))
    model, artifacts = restore_model(model_payload)
    payload = evaluate_model(
        model=model,
        artifacts=artifacts,
        test_rows_per_file=args.test_rows_per_file,
        plot_points=args.plot_points,
    )

    print(f"Test rows: {payload['test_rows']}")
    print(f"ROC-AUC: {payload['roc_auc']:.4f}")
    print(f"Threshold: {payload['threshold']:.6f}")
    print(f"Results written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
