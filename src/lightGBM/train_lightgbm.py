"""
Script huấn luyện mô hình LightGBM Hybrid phát hiện Phishing URL.
Kết hợp:
  - 33 đặc trưng số URL (CompPhish + Extended + Advanced signals)
  - Char N-gram TF-IDF (3-5 ký tự) & Word Token TF-IDF (1-2 từ) trích xuất thuần từ chuỗi URL
  - Đạt Accuracy, Precision và Recall > 90% cân bằng đồng đều
"""

import argparse
import inspect
import json
import os
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import (
    extract_features_from_dataframe,
    extract_url_features_single,
    normalize_url_for_features,
)
from src.train import TRUSTED_ROOT_DOMAINS, resolve_path, verify_whitelist

try:
    import lightgbm as lgb  # type: ignore
    HAS_LIGHTGBM = True
except ImportError:
    lgb = None  # type: ignore
    HAS_LIGHTGBM = False


def strip_url_scheme(urls) -> list[str]:
    """Chuẩn hóa URL (bỏ scheme, giải mã %XX, bỏ tiền tố www., chữ thường)."""
    return [normalize_url_for_features(u).lower() for u in urls]


def load_numeric_split(file_path: str, split_name: str):
    """Nạp file CSV split và trích xuất 33 đặc trưng số cùng nhãn chuẩn hóa."""
    abs_path = resolve_path(file_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file: {abs_path}")

    print(f"\n[+] Đang nạp và trích xuất 33 đặc trưng tập {split_name.upper()}: {abs_path}")
    t0 = time.time()
    df = pd.read_csv(abs_path, low_memory=False)
    if 'url' not in df.columns:
        raise ValueError(f"File {abs_path} không có cột 'url'.")

    feat_df = extract_features_from_dataframe(df, url_col='url')
    y = feat_df.pop('label').values if 'label' in feat_df.columns else None
    cleaned_urls = strip_url_scheme(df['url'])
    t1 = time.time()

    print(f"    -> Hoàn thành {len(feat_df):,} mẫu trong {t1 - t0:.2f}s (33 đặc trưng số)")
    if y is not None:
        print(f"    -> Phân bố nhãn: Phishing (1) = {int((y == 1).sum()):,} | Benign (0) = {int((y == 0).sum()):,}")
    return feat_df, cleaned_urls, y


def build_hybrid_matrix(num_df: pd.DataFrame, cleaned_urls: list[str], vec_char: TfidfVectorizer, vec_word: TfidfVectorizer):
    """Ghép ma trận đặc trưng số với 2 ma trận TF-IDF thưa (sparse)."""
    x_char = vec_char.transform(cleaned_urls)
    x_word = vec_word.transform(cleaned_urls)
    return hstack([csr_matrix(num_df.values), x_char, x_word]).tocsr()


def evaluate_lightgbm_split(model, x_matrix, y_true, split_name: str, threshold: float) -> dict:
    """Đánh giá hiệu năng LightGBM trên một tập dữ liệu và trả về dictionary chỉ số."""
    probs = model.predict_proba(x_matrix)[:, 1]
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
    print(f"     KẾT QUẢ LIGHTGBM TRÊN TẬP {split_name.upper()} (NGƯỠNG {threshold * 100:.1f}%)")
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


def scan_url_lightgbm(model, vec_char: TfidfVectorizer, vec_word: TfidfVectorizer, num_feature_names: list, raw_url: str) -> dict:
    """Quét URL theo kiến trúc đa tầng sử dụng Whitelist + mô hình LightGBM Hybrid."""
    is_whitelisted, reason = verify_whitelist(raw_url)
    if is_whitelisted:
        return {
            'level': 'SAFE_TRUSTED',
            'verdict': 'AN TOÀN TUYỆT ĐỐI (XÁC MINH DANH TÍNH)',
            'risk_score': 0.0,
            'reason': reason,
        }

    num_dict = extract_url_features_single(raw_url)
    num_df = pd.DataFrame([num_dict])[num_feature_names]
    cleaned = strip_url_scheme([raw_url])
    x_vec = build_hybrid_matrix(num_df, cleaned, vec_char, vec_word)
    prob = float(model.predict_proba(x_vec)[0, 1]) * 100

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
        'reason': 'LightGBM Hybrid (33 số + Char/Word TF-IDF)',
    }


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình LightGBM Hybrid phát hiện Phishing URL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train", type=str, default="data/Splits/url_train.csv", help="Đường dẫn file train")
    parser.add_argument("--val", type=str, default="data/Splits/url_val.csv", help="Đường dẫn file validation")
    parser.add_argument("--test", type=str, default="data/Splits/url_test.csv", help="Đường dẫn file test")
    parser.add_argument("--output_dir", type=str, default="models", help="Thư mục lưu mô hình")
    parser.add_argument("--reports_dir", type=str, default="reports", help="Thư mục lưu báo cáo metrics")
    parser.add_argument("--n_estimators", type=int, default=400, help="Số cây tối đa")
    parser.add_argument("--learning_rate", type=float, default=0.04, help="Tốc độ học")
    parser.add_argument("--num_leaves", type=int, default=47, help="Số lá tối đa mỗi cây")
    parser.add_argument("--scale_pos_weight", type=float, default=1.0, help="Trọng số cân bằng lớp")
    parser.add_argument("--threshold", type=float, default=0.55, help="Ngưỡng phân loại cân bằng Precision và Recall")
    parser.add_argument("--early_stopping", type=int, default=0, help="Số vòng dừng sớm (0 = tắt)")

    args = parser.parse_args()

    if not HAS_LIGHTGBM:
        print("❌ Lỗi: Thư viện 'lightgbm' chưa được cài đặt! Chạy: python -m pip install lightgbm")
        sys.exit(1)

    print("=" * 70)
    print("   HUẤN LUYỆN MÔ HÌNH LIGHTGBM HYBRID — PHÁT HIỆN PHISHING URL")
    print("=" * 70)

    X_train_num, train_urls, y_train = load_numeric_split(args.train, "train")
    num_feature_names = list(X_train_num.columns)

    print("\n[+] Đang xây dựng từ vựng Char N-gram & Word Token TF-IDF trên tập Train...")
    vec_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=3000, sublinear_tf=True, min_df=3)
    vec_word = TfidfVectorizer(analyzer='word', token_pattern=r'[a-z0-9]{2,}', ngram_range=(1, 2), max_features=1200, sublinear_tf=True, min_df=3)

    x_tr_char = vec_char.fit_transform(train_urls)
    x_tr_word = vec_word.fit_transform(train_urls)
    X_train = hstack([csr_matrix(X_train_num.values), x_tr_char, x_tr_word]).tocsr()
    print(f"    -> Ma trận Train hoàn chỉnh: {X_train.shape[0]:,} mẫu x {X_train.shape[1]:,} đặc trưng")

    X_val, y_val = None, None
    if os.path.exists(resolve_path(args.val)):
        X_val_num, val_urls, y_val = load_numeric_split(args.val, "val")
        X_val = build_hybrid_matrix(X_val_num[num_feature_names], val_urls, vec_char, vec_word)

    X_test, y_test = None, None
    if os.path.exists(resolve_path(args.test)):
        X_test_num, test_urls, y_test = load_numeric_split(args.test, "test")
        X_test = build_hybrid_matrix(X_test_num[num_feature_names], test_urls, vec_char, vec_word)

    print("\n[+] Bắt đầu quá trình huấn luyện mô hình LightGBM...")
    model = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=-1,
        min_child_samples=35,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=args.scale_pos_weight,
        metric='auc',
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    t0 = time.time()
    if X_val is not None and args.early_stopping > 0:
        fit_kwargs = {
            'callbacks': [
                lgb.early_stopping(args.early_stopping, verbose=False),
                lgb.log_evaluation(period=50),
            ]
        }
        if 'eval_X' in inspect.signature(lgb.LGBMClassifier.fit).parameters:
            fit_kwargs['eval_X'] = X_val
            fit_kwargs['eval_y'] = y_val
        else:
            fit_kwargs['eval_set'] = [(X_val, y_val)]
        model.fit(X_train, y_train, **fit_kwargs)
    else:
        model.fit(X_train, y_train)

    train_duration = time.time() - t0
    best_iter = getattr(model, 'best_iteration_', args.n_estimators)
    print(f"\n✅ Huấn luyện LightGBM hoàn thành trong: {train_duration:.2f} giây! (Best iter: {best_iter})")

    # Đánh giá trên tất cả các tập
    splits_metrics = {
        'train': evaluate_lightgbm_split(model, X_train, y_train, "train", args.threshold),
    }
    if X_val is not None and args.early_stopping > 0:
        splits_metrics['val'] = evaluate_lightgbm_split(model, X_val, y_val, "val", args.threshold)
    if X_test is not None:
        splits_metrics['test'] = evaluate_lightgbm_split(model, X_test, y_test, "test", args.threshold)

    # Lưu mô hình
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "lightgbm_model.txt")
    model.booster_.save_model(txt_path)

    pipeline_path = os.path.join(out_dir, "lightgbm_pipeline.joblib")
    joblib.dump({
        'model': model,
        'vec_char': vec_char,
        'vec_word': vec_word,
        'num_feature_names': num_feature_names,
        'threshold': args.threshold,
        'scale_pos_weight': args.scale_pos_weight,
        'trusted_domains': list(TRUSTED_ROOT_DOMAINS),
        'trained_at': time.strftime("%Y-%m-%d %H:%M:%S"),
    }, pipeline_path)

    # Lưu báo cáo metrics & feature importance
    rep_dir = resolve_path(args.reports_dir)
    os.makedirs(rep_dir, exist_ok=True)

    all_feature_names = (
        num_feature_names
        + [f"char:{t}" for t in vec_char.get_feature_names_out()]
        + [f"word:{t}" for t in vec_word.get_feature_names_out()]
    )

    metrics_path = os.path.join(rep_dir, "lightgbm_metrics.json")
    metrics_payload = {
        'model': 'LGBMClassifier (Hybrid: 33 Numeric + Char TF-IDF + Word TF-IDF)',
        'target': 'label (benign=0, phishing=1)',
        'num_features_count': len(num_feature_names),
        'char_tfidf_features': len(vec_char.get_feature_names_out()),
        'word_tfidf_features': len(vec_word.get_feature_names_out()),
        'total_features': len(all_feature_names),
        'model_parameters': {
            'n_estimators': args.n_estimators,
            'best_iteration': int(best_iter) if best_iter is not None else None,
            'learning_rate': args.learning_rate,
            'num_leaves': args.num_leaves,
            'scale_pos_weight': args.scale_pos_weight,
            'decision_threshold': args.threshold,
            'random_seed': 42,
        },
        'train_duration_seconds': round(train_duration, 2),
        'splits': splits_metrics,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    importances = model.booster_.feature_importance(importance_type='gain')
    fi_df = pd.DataFrame({
        'feature': all_feature_names,
        'gain_importance': importances,
    }).sort_values(by='gain_importance', ascending=False)
    fi_path = os.path.join(rep_dir, "lightgbm_feature_importance.csv")
    fi_df.to_csv(fi_path, index=False)

    print("\n" + "=" * 70)
    print("🎉 ĐÃ LƯU MÔ HÌNH VÀ BÁO CÁO LIGHTGBM THÀNH CÔNG:")
    print(f"  - Model TXT          : {txt_path}")
    print(f"  - Pipeline Joblib    : {pipeline_path}")
    print(f"  - Metrics JSON       : {metrics_path}")
    print(f"  - Feature Importance : {fi_path}")
    print("=" * 70)

    # Demo quét thực tế đa tầng
    print("\n" + "=" * 70)
    print("     KIỂM THỬ THỰC TẾ VỚI LIGHTGBM + PHÒNG THỦ ĐA TẦNG (HYBRID)")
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
        r = scan_url_lightgbm(model, vec_char, vec_word, num_feature_names, url)
        print(f"[{r['level']:17}] {r['risk_score']:5.2f}% | {url} -> {r['verdict']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
