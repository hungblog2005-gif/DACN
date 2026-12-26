"""Export test-set confusion matrices for the trained phishing classifiers.

Run from any directory with: python script/export_confusion_matrices.py
Outputs PNG plots and CSV counts under reports/confusion_matrices/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_extractor import (  # noqa: E402
    extract_features_from_dataframe,
    extract_catboost_features_from_dataframe,
    normalize_url_for_features,
)

LABELS = [0, 1]
LABEL_NAMES = ["Benign (0)", "Phishing (1)"]


def test_data(path: Path) -> tuple[pd.DataFrame, object]:
    df = pd.read_csv(path, low_memory=False)
    if "url" not in df or "label" not in df:
        raise ValueError(f"{path} must contain 'url' and 'label' columns")
    raw_labels = df["label"]
    if pd.api.types.is_numeric_dtype(raw_labels):
        y = raw_labels.astype(int).to_numpy()
    else:
        label_map = {"benign": 0, "phishing": 1, "0": 0, "1": 1}
        y = raw_labels.astype(str).str.strip().str.lower().map(label_map)
        if y.isna().any():
            unknown = sorted(raw_labels[y.isna()].astype(str).unique().tolist())
            raise ValueError(f"Unknown labels in {path}: {unknown}; expected benign/phishing or 0/1")
        y = y.astype(int).to_numpy()
    return df, y


def save_matrix(name: str, y_true, y_pred, output_dir: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    stem = name.lower().replace(" ", "_")
    pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
        output_dir / f"{stem}_confusion_matrix.csv", encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax,
    )
    ax.set_title(f"{name} — Test Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(f"{name}: TN={cm[0, 0]}, FP={cm[0, 1]}, FN={cm[1, 0]}, TP={cm[1, 1]}")


def hybrid_matrix(df: pd.DataFrame, artifact: dict):
    numeric = extract_features_from_dataframe(df, url_col="url")
    if "label" in numeric.columns:
        numeric = numeric.drop(columns=["label"])
    columns = artifact.get("num_feature_names", artifact.get("feature_columns", artifact.get("feature_names")))
    if columns:
        numeric = numeric[columns]
    urls = [normalize_url_for_features(url).lower() for url in df["url"]]
    parts = [csr_matrix(numeric.to_numpy())]
    for key in ("vec_char", "vec_word"):
        vectorizer = artifact.get(key)
        if vectorizer is not None:
            parts.append(vectorizer.transform(urls))
    return hstack(parts).tocsr()


def evaluate_joblib(model_name: str, model_path: Path, df, y, threshold_override):
    if model_name == "catboost":
        import json
        from catboost import CatBoostClassifier, Pool

        artifact = {}
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        artifact["feature_names"] = json.loads((ROOT / "models" / "feature_names.json").read_text(encoding="utf-8")) + [
            "tld", "url_tokens", "dom_ngrams"
        ]
    else:
        artifact = joblib.load(model_path)
        model = artifact.get("model", artifact) if isinstance(artifact, dict) else artifact
    threshold = threshold_override
    if threshold is None:
        threshold = artifact.get("threshold", artifact.get("decision_threshold", 0.5)) if isinstance(artifact, dict) else 0.5
        if model_name == "catboost":
            threshold = 0.625

    if model_name == "catboost":
        features = extract_catboost_features_from_dataframe(df, url_col="url")
        if "label" in features.columns:
            features = features.drop(columns=["label"])
        columns = artifact.get("feature_names")
        if columns:
            features = features[columns]
        matrix = Pool(
            features,
            cat_features=artifact.get("cat_features", ["tld"]),
            text_features=artifact.get("text_features", ["url_tokens", "dom_ngrams"]),
        )
    elif model_name in {"random_forest", "lightgbm", "xgboost"}:
        matrix = hybrid_matrix(df, artifact)
    else:
        raise ValueError(model_name)

    pred = (model.predict_proba(matrix)[:, 1] >= float(threshold)).astype(int)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "Splits" / "url_test.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "confusion_matrices")
    parser.add_argument("--models", nargs="+", default=["random_forest", "catboost", "lightgbm", "xgboost", "phobert"],
                        choices=["random_forest", "catboost", "lightgbm", "xgboost", "phobert"])
    parser.add_argument("--threshold", type=float, default=None, help="Override saved thresholds for classical models")
    parser.add_argument("--phobert-predictions", type=Path, default=ROOT / "reports" / "phobert_v2_test_predictions.csv")
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, y = test_data(args.test)
    paths = {
        "random_forest": ROOT / "models" / "random_forest.joblib",
        "catboost": ROOT / "models" / "catboost_model.cbm",
        "lightgbm": ROOT / "models" / "lightgbm_pipeline.joblib",
        "xgboost": ROOT / "models" / "phishing_pipeline.joblib",
    }
    for name in args.models:
        if name == "phobert":
            pred_df = pd.read_csv(args.phobert_predictions)
            if not {"label_true", "label_pred"}.issubset(pred_df.columns):
                raise ValueError(f"PhoBERT prediction file needs label_true and label_pred: {args.phobert_predictions}")
            # The prediction file was exported in test split order; validate against the test split.
            if len(pred_df) != len(y):
                raise ValueError(f"PhoBERT predictions ({len(pred_df)}) do not match test split ({len(y)} rows)")
            raw_pred = pred_df["label_pred"]
            if pd.api.types.is_numeric_dtype(raw_pred):
                y_pred = raw_pred.astype(int).to_numpy()
            else:
                label_map = {"benign": 0, "phishing": 1}
                y_pred = raw_pred.astype(str).str.strip().str.lower().map(label_map)
                if y_pred.isna().any():
                    raise ValueError("PhoBERT label_pred must contain only benign/phishing or 0/1")
                y_pred = y_pred.astype(int).to_numpy()
            save_matrix(name, y, y_pred, args.output_dir)
            continue
        model_path = paths[name]
        if not model_path.is_file():
            print(f"SKIP {name}: model file not found: {model_path}")
            continue
        save_matrix(name, y, evaluate_joblib(name, model_path, df, y, args.threshold), args.output_dir)

    print(f"\nConfusion matrices saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
