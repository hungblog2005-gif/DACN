"""
Script huấn luyện mô hình XGBoost Hybrid phát hiện Phishing URL.
Kết hợp:
  - 33 đặc trưng số URL đã chuẩn hóa (bỏ tiền tố www., giải mã %XX)
  - Char N-gram TF-IDF (2-5 ký tự, max 3.000) và Word Token TF-IDF (1-2 từ, max 1.200)
  - Tương thích ngược hoàn toàn với website/backend.py
"""

import argparse
import json
import os
import re
import sys
import time

import joblib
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import (
    extract_features_from_dataframe,
    extract_url_features_single,
    normalize_url_for_features,
)

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

TRUSTED_ROOT_DOMAINS = {
    'vnexpress.net', 'tuoitre.vn', 'thanhnien.vn', 'dantri.com.vn', 'vietnamnet.vn',
    'laodong.vn', 'tienphong.vn', 'vtv.vn', 'vov.vn', 'zingnews.vn', 'znews.vn',
    'cafef.vn', 'cafebiz.vn', 'kenh14.vn', 'soha.vn', 'genk.vn', 'baomoi.com',
    'chinhphu.vn', 'dichvucong.gov.vn', 'monre.gov.vn', 'mof.gov.vn', 'molisa.gov.vn',
    'vietcombank.com.vn', 'bidv.com.vn', 'vietinbank.vn', 'mbbank.com.vn',
    'techcombank.com', 'techcombank.com.vn', 'agribank.com.vn', 'vpbank.com.vn',
    'acb.com.vn', 'sacombank.com.vn', 'tpbank.vn', 'vpb.com.vn', 'hdbank.com.vn',
    'shopee.vn', 'lazada.vn', 'tiki.vn', 'sendo.vn', 'viettel.vn', 'vietteltelecom.vn',
    'vnpost.vn', 'fpt.vn', 'fptshop.com.vn', 'thegioididong.com', 'dienmayxanh.com',
    'google.com', 'google.com.vn', 'facebook.com', 'fb.com', 'youtube.com',
    'zalo.me', 'github.com', 'microsoft.com', 'apple.com', 'wikipedia.org', 'cloudflare.com',
}


def verify_whitelist(raw_url: str):
    """Kiểm tra tên miền có thuộc Danh sách Trắng uy tín không."""
    u = str(raw_url).strip()
    scheme_stripped = re.sub(r'^[a-zA-Z]+://', '', u)
    domain = scheme_stripped.split('/')[0].split('?')[0].lower()
    if domain.endswith('.gov.vn') or domain == 'gov.vn':
        return True, 'Cổng thông tin / Dịch vụ công Cơ quan Nhà nước (.gov.vn)'
    if domain.endswith('.edu.vn') or domain == 'edu.vn':
        return True, 'Cơ sở Giáo dục / Đại học Quốc gia (.edu.vn)'
    for trusted in TRUSTED_ROOT_DOMAINS:
        if domain == trusted or domain.endswith('.' + trusted):
            return True, f'Tên miền uy tín đã xác minh ({trusted})'
    return False, None


def resolve_path(p: str) -> str:
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    if os.path.exists(p):
        return os.path.abspath(p)
    return os.path.abspath(os.path.join(PROJECT_ROOT, p))


def load_numeric_split(file_path: str, split_name: str):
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
    cleaned_urls = [normalize_url_for_features(u).lower() for u in df['url']]
    print(f"    -> Hoàn thành {len(feat_df):,} mẫu trong {time.time() - t0:.2f}s (33 đặc trưng số)")
    if y is not None:
        print(f"    -> Phân bố nhãn: Phishing (1) = {int((y == 1).sum()):,} | Benign (0) = {int((y == 0).sum()):,}")
    return feat_df, cleaned_urls, y


def build_hybrid_matrix(num_df: pd.DataFrame, cleaned_urls: list[str], vec_char: TfidfVectorizer, vec_word: TfidfVectorizer):
    return hstack([csr_matrix(num_df.values), vec_char.transform(cleaned_urls), vec_word.transform(cleaned_urls)]).tocsr()


def evaluate_xgb_split(model, x_mat, y_sp, split_name: str, threshold: float) -> dict:
    probs = model.predict_proba(x_mat)[:, 1]
    preds = (probs >= threshold).astype(int)
    acc = float(accuracy_score(y_sp, preds))
    prec = float(precision_score(y_sp, preds, zero_division=0))
    rec = float(recall_score(y_sp, preds, zero_division=0))
    f1 = float(f1_score(y_sp, preds, zero_division=0))
    auc = float(roc_auc_score(y_sp, probs))
    cm = confusion_matrix(y_sp, preds)

    print("\n" + "=" * 70)
    print(f"     KẾT QUẢ XGBOOST HYBRID TRÊN TẬP {split_name.upper()} (NGƯỠNG {threshold*100:.1f}%)")
    print("=" * 70)
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall   : {rec*100:.2f}%")
    print(f"F1-Score : {f1*100:.2f}%")
    print(f"ROC-AUC  : {auc:.4f}")
    print("\nChi tiết Classification Report:")
    print(classification_report(y_sp, preds, target_names=['Benign (0)', 'Phishing (1)'], digits=4))
    print(f"Confusion Matrix:\n  [TN={cm[0,0]}, FP={cm[0,1]}]\n  [FN={cm[1,0]}, TP={cm[1,1]}]")
    return {
        'rows': int(len(y_sp)),
        'class_counts': {'benign': int((y_sp == 0).sum()), 'phishing': int((y_sp == 1).sum())},
        'threshold': float(threshold),
        'accuracy': acc,
        'precision_phishing': prec,
        'recall_phishing': rec,
        'f1_phishing': f1,
        'roc_auc': auc,
        'confusion_matrix_labels_benign_phishing': cm.tolist(),
    }


def scan_url_multilevel(model, num_feature_names, vec_char, vec_word, raw_url: str):
    is_whitelisted, reason = verify_whitelist(raw_url)
    if is_whitelisted:
        return {'level': 'SAFE_TRUSTED', 'verdict': 'AN TOÀN TUYỆT ĐỐI (XÁC MINH DANH TÍNH)', 'risk_score': 0.0, 'reason': reason}
    num_df = pd.DataFrame([extract_url_features_single(raw_url)])[num_feature_names]
    cleaned = [normalize_url_for_features(raw_url).lower()]
    prob = float(model.predict_proba(build_hybrid_matrix(num_df, cleaned, vec_char, vec_word))[0, 1]) * 100
    if prob >= 75.0:
        level, verdict = 'CRITICAL_PHISHING', 'LỪA ĐẢO NGUY HIỂM / CRITICAL PHISHING'
    elif prob >= 50.0:
        level, verdict = 'SUSPICIOUS', 'CẢNH BÁO NGHI VẤN / SUSPICIOUS'
    else:
        level, verdict = 'BENIGN', 'AN TOÀN / BENIGN'
    return {'level': level, 'verdict': verdict, 'risk_score': round(prob, 2), 'reason': 'XGBoost Hybrid (33 số + 4.200 TF-IDF)'}


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình XGBoost Hybrid (33 số + 4.200 TF-IDF) phát hiện Phishing URL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train", type=str, default="data/Splits/url_train.csv")
    parser.add_argument("--val", type=str, default="data/Splits/url_val.csv")
    parser.add_argument("--test", type=str, default="data/Splits/url_test.csv")
    parser.add_argument("--output_dir", type=str, default="models")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--scale_pos_weight", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--max_depth", type=int, default=8)
    args = parser.parse_args()

    if not HAS_XGBOOST:
        print("Lỗi: Thư viện 'xgboost' chưa được cài đặt!")
        sys.exit(1)

    print("=" * 70)
    print("   HUẤN LUYỆN MÔ HÌNH XGBOOST HYBRID (33 SỐ + 4.200 TF-IDF)")
    print("=" * 70)

    X_train_num, train_urls, y_train = load_numeric_split(args.train, "train")
    num_feature_names = list(X_train_num.columns)

    print("\n[+] Đang xây dựng từ vựng Char/Word TF-IDF trên tập Train...")
    vec_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=3000, sublinear_tf=True, min_df=3)
    vec_word = TfidfVectorizer(analyzer='word', token_pattern=r'[a-z0-9]{2,}', ngram_range=(1, 2), max_features=1200, sublinear_tf=True, min_df=3)
    X_train = hstack([csr_matrix(X_train_num.values), vec_char.fit_transform(train_urls), vec_word.fit_transform(train_urls)]).tocsr()
    print(f"    -> Ma trận Train hoàn chỉnh: {X_train.shape[0]:,} mẫu x {X_train.shape[1]:,} đặc trưng")

    X_val, y_val = None, None
    if os.path.exists(resolve_path(args.val)):
        X_val_num, val_urls, y_val = load_numeric_split(args.val, "val")
        X_val = build_hybrid_matrix(X_val_num[num_feature_names], val_urls, vec_char, vec_word)

    X_test, y_test = None, None
    if os.path.exists(resolve_path(args.test)):
        X_test_num, test_urls, y_test = load_numeric_split(args.test, "test")
        X_test = build_hybrid_matrix(X_test_num[num_feature_names], test_urls, vec_char, vec_word)

    print("\n[+] Bắt đầu huấn luyện mô hình XGBoost Hybrid...")
    model = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=0.85,
        colsample_bytree=0.70,
        min_child_weight=1,
        reg_alpha=0.2,
        reg_lambda=1.5,
        scale_pos_weight=args.scale_pos_weight,
        objective='binary:logistic',
        eval_metric='auc',
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
    )
    t0 = time.time()
    model.fit(X_train, y_train, verbose=False)
    print(f"\n✅ Huấn luyện XGBoost Hybrid hoàn thành trong: {time.time() - t0:.2f} giây!")

    splits_metrics = {'train': evaluate_xgb_split(model, X_train, y_train, "train", args.threshold)}
    if X_val is not None and y_val is not None:
        splits_metrics['val'] = evaluate_xgb_split(model, X_val, y_val, "val", args.threshold)
    if X_test is not None and y_test is not None:
        splits_metrics['test'] = evaluate_xgb_split(model, X_test, y_test, "test", args.threshold)

    rep_dir = resolve_path("reports")
    os.makedirs(rep_dir, exist_ok=True)
    with open(os.path.join(rep_dir, "xgboost_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({
            'model': 'XGBoost Hybrid (33 num + 4200 TF-IDF)',
            'threshold': args.threshold,
            'splits': splits_metrics,
        }, f, indent=2, ensure_ascii=False)

    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    model.save_model(os.path.join(out_dir, "xgboost_model.json"))
    joblib.dump({
        'model': model,
        'feature_names': num_feature_names,
        'num_feature_names': num_feature_names,
        'vec_char': vec_char,
        'vec_word': vec_word,
        'threshold': args.threshold,
        'trusted_domains': list(TRUSTED_ROOT_DOMAINS),
        'scale_pos_weight': args.scale_pos_weight,
        'trained_at': time.strftime("%Y-%m-%d %H:%M:%S"),
    }, os.path.join(out_dir, "phishing_pipeline.joblib"))

    print("\n" + "=" * 70)
    print("     KIỂM THỬ THỰC TẾ VỚI XGBOOST HYBRID")
    print("=" * 70)
    for url in [
        "https://vnexpress.net",
        "http://vnexpress24h.online",
        "https://vietcombank.com.vn",
        "http://vietcombank-ebank.online/login.php",
        "https://dichvucong.gov.vn",
        "http://dvc-dancu-quocgia.xyz",
    ]:
        r = scan_url_multilevel(model, num_feature_names, vec_char, vec_word, url)
        print(f"[{r['level']:17}] {r['risk_score']:5.2f}% | {url} -> {r['verdict']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
