"""Evaluate the saved XGBoost classifier on the held-out test split."""
import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from src.train import load_and_prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-in", type=Path, default=ROOT / "models/phishing_pipeline.joblib")
    parser.add_argument("--test", type=Path, default=ROOT / "data/PhishVN_v3.1.0_open/data/splits/url_test.csv")
    parser.add_argument("--metrics-out", type=Path, default=ROOT / "reports/xgboost_test_metrics.json")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    artifact = joblib.load(args.model_in)
    threshold = args.threshold if args.threshold is not None else artifact.get("threshold", 0.5)
    if not 0 <= threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    features, labels, _ = load_and_prepare_data(str(args.test), "test")
    if labels is None or set(labels) != {0, 1}:
        raise ValueError("Test data must contain labels 0 and 1.")
    probabilities = artifact["model"].predict_proba(features[artifact["feature_names"]])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "rows": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_phishing": float(precision_score(labels, predictions, zero_division=0)),
        "recall_phishing": float(recall_score(labels, predictions, zero_division=0)),
        "f1_phishing": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix_labels_benign_phishing": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(labels, predictions, labels=[0, 1],
            target_names=["benign", "phishing"], output_dict=True, zero_division=0),
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps({"threshold": threshold, "metrics": metrics},
        ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [
        ("So URL", f"{metrics['rows']:,}"),
        ("Nguong", f"{threshold:.4f}"),
        ("Accuracy", f"{metrics['accuracy']:.2%}"),
        ("Precision (phishing)", f"{metrics['precision_phishing']:.2%}"),
        ("Recall (phishing)", f"{metrics['recall_phishing']:.2%}"),
        ("F1 (phishing)", f"{metrics['f1_phishing']:.2%}"),
        ("ROC-AUC", f"{metrics['roc_auc']:.4f}"),
    ]
    print("\nXGBoost - Ket qua test")
    print("+----------------------+------------+")
    for name, value in rows:
        print(f"| {name:<20} | {value:>10} |")
    print("+----------------------+------------+")
    (tn, fp), (fn, tp) = metrics["confusion_matrix_labels_benign_phishing"]
    print("\nConfusion matrix")
    print("+----------+------------+------------+")
    print("| Actual   |     Benign |   Phishing |")
    print("+----------+------------+------------+")
    print(f"| Benign   | {tn:>10,} | {fp:>10,} |")
    print(f"| Phishing | {fn:>10,} | {tp:>10,} |")
    print("+----------+------------+------------+")
    print("Saved:", args.metrics_out)


if __name__ == "__main__":
    main()
