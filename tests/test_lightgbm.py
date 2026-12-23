"""Evaluate the saved LightGBM model on the held-out test split."""
import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
from src.lightGBM.train_lightgbm import (
    load_numeric_split, build_hybrid_matrix, evaluate_lightgbm_split,
)

DEFAULT_TEST = ROOT / "data/PhishVN_v3.1.0_open/data/splits/url_test.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-in", type=Path, default=ROOT / "models/lightgbm_pipeline.joblib")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--metrics-out", type=Path, default=ROOT / "reports/lightgbm_test_metrics.json")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    artifact = joblib.load(args.model_in)
    threshold = args.threshold if args.threshold is not None else artifact["threshold"]
    if not 0 <= threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    features, urls, labels = load_numeric_split(str(args.test), "test")
    if labels is None or set(labels) != {0, 1}:
        raise ValueError("Test data must contain labels 0 and 1.")
    matrix = build_hybrid_matrix(features[artifact["num_feature_names"]], urls,
                                 artifact["vec_char"], artifact["vec_word"])
    metrics = evaluate_lightgbm_split(artifact["model"], matrix, labels, "test", threshold)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps({"threshold": threshold, "metrics": metrics},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", args.metrics_out)


if __name__ == "__main__":
    main()
