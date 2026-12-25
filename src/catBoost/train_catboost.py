"""
Script huấn luyện mô hình CatBoost Multimodal phát hiện Phishing URL.
Kết hợp:
  - 33 đặc trưng số URL (CompPhish + Extended + Advanced signals)
  - 1 đặc trưng phân loại (tld)
  - 2 đặc trưng văn bản (url_tokens, dom_ngrams) xử lý trực tiếp bằng CatBoost Pool
"""

import argparse
import json
import os
import sys
import time

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import (
    extract_catboost_features_from_dataframe,
    extract_url_features_single,
    extract_url_text_signals,
)
from src.train import TRUSTED_ROOT_DOMAINS, resolve_path, verify_whitelist

try:
    from catboost import CatBoostClassifier, Pool  # type: ignore
    HAS_CATBOOST = True
except ImportError:
    CatBoostClassifier = None  # type: ignore
    Pool = None  # type: ignore
    HAS_CATBOOST = False

CAT_FEATURES = ['tld']
TEXT_FEATURES = ['url_tokens', 'dom_ngrams']


def load_catboost_split(file_path: str, split_name: str):
    """Đọc tập dữ liệu CSV thô và xây dựng bảng đặc trưng CatBoost (33 số + 1 cat + 2 text)."""
    abs_path = resolve_path(file_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file: {abs_path}")

    print(f"\n[+] Đang nạp và trích xuất đặc trưng tập {split_name.upper()}: {abs_path}")
    t0 = time.time()
    df = pd.read_csv(abs_path, low_memory=False)
    if 'url' not in df.columns:
        raise ValueError(f"File {abs_path} không có cột 'url'.")

    feat_df = extract_catboost_features_from_dataframe(df, url_col='url')
    y = feat_df.pop('label').values if 'label' in feat_df.columns else None
    t1 = time.time()

    print(f"    -> Hoàn thành {len(feat_df):,} mẫu trong {t1 - t0:.2f}s (Tổng {len(feat_df.columns)} cột đặc trưng)")
    if y is not None:
        print(f"    -> Phân bố nhãn: Phishing (1) = {int((y == 1).sum()):,} | Benign (0) = {int((y == 0).sum()):,}")
    return feat_df, y


def evaluate_catboost_split(model, pool: "Pool", y_true, split_name: str, threshold: float) -> dict:
    """Đánh giá hiệu năng CatBoost trên một tập dữ liệu và trả về dictionary chỉ số."""
    probs = model.predict_proba(pool)[:, 1]
    preds = (probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auc = float(roc_auc_score(y_true, probs))
    cm = confusion_matrix(y_true, preds)
    report_dict = classification_report(
        y_true, preds, target_names=['benign', 'phishing'], output_dict=True, zero_division=0
    )

    print("\n" + "=" * 70)
    print(f"     KẾT QUẢ CATBOOST TRÊN TẬP {split_name.upper()} (NGƯỠNG {threshold * 100:.0f}%)")
    print("=" * 70)
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall   : {rec * 100:.2f}%")
    print(f"F1-Score : {f1 * 100:.2f}%")
    print(f"ROC-AUC  : {auc:.4f}")
    print("\nChi tiết Classification Report:")
    print(classification_report(y_true, preds, target_names=['Benign (0)', 'Phishing (1)'], digits=4))
    print(f"Confusion Matrix:\n  [TN={cm[0, 0]}, FP={cm[0, 1]}]\n  [FN={cm[1, 0]}, TP={cm[1, 1]}]")

    return {
        'rows': int(len(y_true)),
        'class_counts': {
            'benign': int((y_true == 0).sum()),
            'phishing': int((y_true == 1).sum()),
        },
        'accuracy': acc,
        'precision_phishing': prec,
        'recall_phishing': rec,
        'f1_phishing': f1,
        'roc_auc': auc,
        'confusion_matrix_labels_benign_phishing': cm.tolist(),
        'classification_report': report_dict,
    }


def scan_url_catboost(model, feature_names: list, raw_url: str) -> dict:
    """Quét URL theo kiến trúc đa tầng sử dụng Whitelist + mô hình CatBoost."""
    is_whitelisted, reason = verify_whitelist(raw_url)
    if is_whitelisted:
        return {
            'level': 'SAFE_TRUSTED',
            'verdict': 'AN TOÀN TUYỆT ĐỐI (XÁC MINH DANH TÍNH)',
            'risk_score': 0.0,
            'reason': reason,
        }

    row_dict = {}
    row_dict.update(extract_url_features_single(raw_url))
    row_dict.update(extract_url_text_signals(raw_url))
    df_row = pd.DataFrame([row_dict])[feature_names]
    pool = Pool(df_row, cat_features=CAT_FEATURES, text_features=TEXT_FEATURES)
    prob = float(model.predict_proba(pool)[0, 1]) * 100

    if prob >= 75.0:
        level, verdict = 'CRITICAL_PHISHING', 'LỪA ĐẢO NGUY HIỂM / CRITICAL PHISHING'
    elif prob >= 50.0:
        level, verdict = 'SUSPICIOUS', 'CẢNH BÁO NGHI VẤN / SUSPICIOUS'
    else:
        level, verdict = 'BENIGN', 'AN TOÀN / BENIGN'

    return {
        'level': level,
        'verdict': verdict,
        'risk_score': round(prob, 2),
        'reason': 'CatBoost Multimodal (33 số + tld + text)',
    }


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình CatBoost phát hiện Phishing URL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train", type=str, default="data/Splits/url_train.csv", help="Đường dẫn file train thô")
    parser.add_argument("--val", type=str, default="data/Splits/url_val.csv", help="Đường dẫn file validation thô")
    parser.add_argument("--test", type=str, default="data/Splits/url_test.csv", help="Đường dẫn file test thô")
    parser.add_argument("--output_dir", type=str, default="models", help="Thư mục lưu mô hình")
    parser.add_argument("--reports_dir", type=str, default="reports", help="Thư mục lưu báo cáo metrics")
    parser.add_argument("--iterations", type=int, default=450, help="Số vòng lặp")
    parser.add_argument("--learning_rate", type=float, default=0.06, help="Tốc độ học")
    parser.add_argument("--depth", type=int, default=7, help="Độ sâu cây")
    parser.add_argument("--l2_leaf_reg", type=float, default=3.0, help="Hệ số điều chuẩn L2")
    parser.add_argument("--scale_pos_weight", type=float, default=1.0, help="Trọng số cân bằng lớp")
    parser.add_argument("--threshold", type=float, default=0.625, help="Ngưỡng phân loại cân bằng Precision và Recall")
    parser.add_argument("--early_stopping", type=int, default=0, help="Số vòng dừng sớm (0 = tắt để tránh dừng sớm ở vòng 25)")

    args = parser.parse_args()

    if not HAS_CATBOOST:
        print("❌ Lỗi: Thư viện 'catboost' chưa được cài đặt! Chạy: python -m pip install catboost")
        sys.exit(1)

    print("=" * 70)
    print("   HUẤN LUYỆN MÔ HÌNH CATBOOST MULTIMODAL — PHÁT HIỆN PHISHING URL")
    print("=" * 70)

    X_train, y_train = load_catboost_split(args.train, "train")
    feature_names = list(X_train.columns)
    train_pool = Pool(X_train, y_train, cat_features=CAT_FEATURES, text_features=TEXT_FEATURES)

    val_pool, X_val, y_val = None, None, None
    if os.path.exists(resolve_path(args.val)):
        X_val, y_val = load_catboost_split(args.val, "val")
        X_val = X_val[feature_names]
        val_pool = Pool(X_val, y_val, cat_features=CAT_FEATURES, text_features=TEXT_FEATURES)

    test_pool, X_test, y_test = None, None, None
    if os.path.exists(resolve_path(args.test)):
        X_test, y_test = load_catboost_split(args.test, "test")
        X_test = X_test[feature_names]
        test_pool = Pool(X_test, y_test, cat_features=CAT_FEATURES, text_features=TEXT_FEATURES)

    print("\n[+] Bắt đầu quá trình huấn luyện mô hình CatBoost...")
    model = CatBoostClassifier(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        scale_pos_weight=args.scale_pos_weight,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=42,
        thread_count=-1,
        verbose=100,
    )

    t0 = time.time()
    if val_pool is not None and args.early_stopping > 0:
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=args.early_stopping)
    else:
        model.fit(train_pool)
    train_duration = time.time() - t0
    print(f"\n✅ Huấn luyện CatBoost hoàn thành trong: {train_duration:.2f} giây! (Best iter: {model.get_best_iteration()})")

    # Đánh giá trên tất cả các tập
    splits_metrics = {
        'train': evaluate_catboost_split(model, train_pool, y_train, "train", args.threshold),
    }
    if val_pool is not None:
        splits_metrics['val'] = evaluate_catboost_split(model, val_pool, y_val, "val", args.threshold)
    if test_pool is not None:
        splits_metrics['test'] = evaluate_catboost_split(model, test_pool, y_test, "test", args.threshold)

    # Lưu mô hình
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    cbm_path = os.path.join(out_dir, "catboost_model.cbm")
    model.save_model(cbm_path)

    pipeline_path = os.path.join(out_dir, "catboost_pipeline.joblib")
    joblib.dump({
        'model': model,
        'feature_names': feature_names,
        'cat_features': CAT_FEATURES,
        'text_features': TEXT_FEATURES,
        'threshold': args.threshold,
        'scale_pos_weight': args.scale_pos_weight,
        'trusted_domains': list(TRUSTED_ROOT_DOMAINS),
        'trained_at': time.strftime("%Y-%m-%d %H:%M:%S"),
    }, pipeline_path)

    # Lưu báo cáo metrics & feature importance
    rep_dir = resolve_path(args.reports_dir)
    os.makedirs(rep_dir, exist_ok=True)

    metrics_path = os.path.join(rep_dir, "catboost_metrics.json")
    metrics_payload = {
        'model': 'CatBoostClassifier (Multimodal: 33 Numeric + Categorical tld + Text tokens/ngrams)',
        'target': 'label (benign=0, phishing=1)',
        'features': feature_names,
        'cat_features': CAT_FEATURES,
        'text_features': TEXT_FEATURES,
        'model_parameters': {
            'iterations': args.iterations,
            'best_iteration': int(model.get_best_iteration()) if model.get_best_iteration() is not None else None,
            'learning_rate': args.learning_rate,
            'depth': args.depth,
            'l2_leaf_reg': args.l2_leaf_reg,
            'scale_pos_weight': args.scale_pos_weight,
            'decision_threshold': args.threshold,
            'random_seed': 42,
        },
        'train_duration_seconds': round(train_duration, 2),
        'splits': splits_metrics,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.get_feature_importance(train_pool),
    }).sort_values(by='importance', ascending=False)
    fi_path = os.path.join(rep_dir, "catboost_feature_importance.csv")
    fi_df.to_csv(fi_path, index=False)

    print("\n" + "=" * 70)
    print("🎉 ĐÃ LƯU MÔ HÌNH VÀ BÁO CÁO CATBOOST THÀNH CÔNG:")
    print(f"  - Model CBM          : {cbm_path}")
    print(f"  - Pipeline Joblib    : {pipeline_path}")
    print(f"  - Metrics JSON       : {metrics_path}")
    print(f"  - Feature Importance : {fi_path}")
    print("=" * 70)

    # Demo quét thực tế đa tầng
    print("\n" + "=" * 70)
    print("     KIỂM THỬ THỰC TẾ VỚI CATBOOST + PHÒNG THỦ ĐA TẦNG (HYBRID)")
    print("=" * 70)
    demo_urls = [
        "https://vnexpress.net",
        "http://vnexpress24h.online",
        "https://vietcombank.com.vn",
        "http://vietcombank-ebank.online/login.php",
        "https://dichvucong.gov.vn",
        "http://dvc-dancu-quocgia.xyz",
        "http://nhantienquoctej13.vercel.app",
    ]
    for url in demo_urls:
        r = scan_url_catboost(model, feature_names, url)
        print(f"[{r['level']:17}] {r['risk_score']:5.2f}% | {url} -> {r['verdict']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
