"""Train a Random Forest Hybrid (33 numeric URL features + 2,800 Char/Word TF-IDF)
on the official PhishVN splits (normalized: www. stripped, %XX decoded).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extractor import (
    extract_features_from_dataframe,
    normalize_url_for_features,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "Splits"
DEFAULT_MODEL_OUT = PROJECT_ROOT / "models" / "random_forest.joblib"
DEFAULT_TRAINING_METRICS_OUT = PROJECT_ROOT / "reports" / "random_forest_training_metrics.json"
DEFAULT_TEST_METRICS_OUT = PROJECT_ROOT / "reports" / "random_forest_test_metrics.json"


def load_split(path: Path, split_name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    print(f"\n[+] Đang nạp và trích xuất 33 đặc trưng tập {split_name.upper()}: {path}")
    t0 = time.time()
    df = pd.read_csv(path, low_memory=False)
    feat_df = extract_features_from_dataframe(df, url_col="url")
    y = feat_df.pop("label").values
    urls = [normalize_url_for_features(u).lower() for u in df["url"]]
    print(f"    -> Hoàn thành {len(feat_df):,} mẫu trong {time.time() - t0:.2f}s")
    print(f"    -> Phân bố nhãn: Phishing (1) = {int((y == 1).sum()):,} | Benign (0) = {int((y == 0).sum()):,}")
    return feat_df, urls, y


def eval_split(model, x_mat, y_true, split_name: str, threshold: float) -> dict:
    probs = model.predict_proba(x_mat)[:, 1]
    preds = (probs >= threshold).astype(int)
    acc = float(accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auc = float(roc_auc_score(y_true, probs))
    cm = confusion_matrix(y_true, preds)
    print("\n" + "=" * 70)
    print(f"   KẾT QUẢ RANDOM FOREST HYBRID TRÊN TẬP {split_name.upper()} (NGƯỠNG {threshold * 100:.1f}%)")
    print("=" * 70)
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall   : {rec * 100:.2f}%")
    print(f"F1-Score : {f1 * 100:.2f}%")
    print(f"ROC-AUC  : {auc:.4f}")
    print("\nChi tiết Classification Report:")
    print(classification_report(y_true, preds, target_names=["Benign (0)", "Phishing (1)"], digits=4))
    print(f"Confusion Matrix:\n  [TN={cm[0, 0]}, FP={cm[0, 1]}]\n  [FN={cm[1, 0]}, TP={cm[1, 1]}]")
    return {
        "rows": int(len(y_true)),
        "class_counts": {"benign": int((y_true == 0).sum()), "phishing": int((y_true == 1).sum())},
        "threshold": float(threshold),
        "accuracy": acc,
        "precision_phishing": prec,
        "recall_phishing": rec,
        "f1_phishing": f1,
        "roc_auc": auc,
        "confusion_matrix_labels_benign_phishing": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest Hybrid on PhishVN splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--threshold", type=float, default=0.54)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    args = parser.parse_args()

    print("=" * 70)
    print("   HUẤN LUYỆN MÔ HÌNH RANDOM FOREST HYBRID (33 SỐ + 2.800 TF-IDF)")
    print("=" * 70)

    X_tr_num, tr_urls, y_tr = load_split(args.data_dir / "url_train.csv", "train")
    X_va_num, va_urls, y_va = load_split(args.data_dir / "url_val.csv", "val")
    X_te_num, te_urls, y_te = load_split(args.data_dir / "url_test.csv", "test")
    cols = list(X_tr_num.columns)

    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=2000, sublinear_tf=True, min_df=3)
    vw = TfidfVectorizer(analyzer="word", token_pattern=r"[a-z0-9]{2,}", ngram_range=(1, 2), max_features=800, sublinear_tf=True, min_df=3)

    X_tr = hstack([csr_matrix(X_tr_num[cols].values), vc.fit_transform(tr_urls), vw.fit_transform(tr_urls)]).tocsr()
    X_va = hstack([csr_matrix(X_va_num[cols].values), vc.transform(va_urls), vw.transform(va_urls)]).tocsr()
    X_te = hstack([csr_matrix(X_te_num[cols].values), vc.transform(te_urls), vw.transform(te_urls)]).tocsr()
    print(f"    -> Ma trận Train hoàn chỉnh: {X_tr.shape[0]:,} mẫu x {X_tr.shape[1]:,} đặc trưng")

    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_tr, y_tr)
    print(f"\n✅ Huấn luyện Random Forest Hybrid hoàn thành trong: {time.time() - t0:.2f} giây!")

    res_tr = eval_split(model, X_tr, y_tr, "train", args.threshold)
    res_va = eval_split(model, X_va, y_va, "val", args.threshold)
    res_te = eval_split(model, X_te, y_te, "test", args.threshold)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": cols,
            "num_feature_names": cols,
            "vec_char": vc,
            "vec_word": vw,
            "threshold": args.threshold,
            "label_mapping": {"benign": 0, "phishing": 1},
        },
        args.model_out,
    )

    DEFAULT_TRAINING_METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_TRAINING_METRICS_OUT.write_text(
        json.dumps({"threshold": args.threshold, "final_metrics": {"train": res_tr, "val": res_va}, "test": res_te}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    DEFAULT_TEST_METRICS_OUT.write_text(
        json.dumps({"threshold": args.threshold, "metrics": res_te}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n✅ Đã lưu mô hình và báo cáo Random Forest Hybrid tại: {args.model_out}")


if __name__ == "__main__":
    main()
