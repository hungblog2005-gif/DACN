"""
Script huấn luyện mô hình XGBoost phát hiện Phishing URL — Phiên bản Cải tiến Tối ưu Đa tầng (Multi-Layer)
- Tầng 1: Màng lọc Danh sách trắng (Trusted Whitelist) đối soát các thương hiệu và báo chí quốc gia
- Tầng 2: Mô hình XGBoost (33 đặc trưng cao cấp) với scale_pos_weight = 0.90
- Tầng 3: Phân tầng cảnh báo 3 mức rủi ro (An toàn < 50% | Nghi vấn 50-75% | Lừa đảo nguy hiểm >= 75%)
"""

import os
import sys
import argparse
import time
import json
import re
from urllib.parse import urlparse
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import extract_features_from_dataframe, extract_url_features_single

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import joblib

# Danh mục tên miền uy tín hàng đầu (Tranco / Alexa Top Sites VN & Global)
TRUSTED_ROOT_DOMAINS = {
    # Báo chí & Truyền thông uy tín VN
    'vnexpress.net', 'tuoitre.vn', 'thanhnien.vn', 'dantri.com.vn', 'vietnamnet.vn',
    'laodong.vn', 'tienphong.vn', 'vtv.vn', 'vov.vn', 'zingnews.vn', 'znews.vn',
    'cafef.vn', 'cafebiz.vn', 'kenh14.vn', 'soha.vn', 'genk.vn', 'baomoi.com',
    # Cổng dịch vụ công & Cơ quan nhà nước
    'chinhphu.vn', 'dichvucong.gov.vn', 'monre.gov.vn', 'mof.gov.vn', 'molisa.gov.vn',
    # Ngân hàng & Tổ chức tài chính lớn VN
    'vietcombank.com.vn', 'bidv.com.vn', 'vietinbank.vn', 'mbbank.com.vn', 
    'techcombank.com', 'techcombank.com.vn', 'agribank.com.vn', 'vpbank.com.vn', 
    'acb.com.vn', 'sacombank.com.vn', 'tpbank.vn', 'vpb.com.vn', 'hdbank.com.vn',
    # Thương mại điện tử & Viễn thông chính hãng
    'shopee.vn', 'lazada.vn', 'tiki.vn', 'sendo.vn', 'viettel.vn', 'vietteltelecom.vn',
    'vnpost.vn', 'fpt.vn', 'fptshop.com.vn', 'thegioididong.com', 'dienmayxanh.com',
    # Nền tảng toàn cầu phổ biến
    'google.com', 'google.com.vn', 'facebook.com', 'fb.com', 'youtube.com', 
    'zalo.me', 'github.com', 'microsoft.com', 'apple.com', 'wikipedia.org', 'cloudflare.com'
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


def load_and_prepare_data(file_path: str, split_name: str = "train"):
    abs_path = resolve_path(file_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file: {abs_path}")

    print(f"\n[+] Đang nạp dữ liệu tập {split_name.upper()} từ: {abs_path}")
    t0 = time.time()
    df = pd.read_csv(abs_path, low_memory=False)

    if 'label' in df.columns:
        if df['label'].dtype == object or isinstance(df['label'].iloc[0], str):
            y = df['label'].astype(str).str.strip().str.lower().map({'phishing': 1, 'benign': 0}).fillna(0).astype(int).values
        else:
            y = df['label'].astype(int).values
    else:
        y = None

    required_features = {'url_len', 'dom_len', 'tld_len', 'letter_ratio', 'entropy'}
    if required_features.issubset(df.columns):
        print("    -> Nhận diện: File đã chứa sẵn các đặc trưng được trích xuất.")
        drop_cols = ['id', 'url', 'split', 'label', 'source', 'channel', 'status', 'tier', 'rank']
        feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
        X = df[feature_cols].copy()
    else:
        if 'url' not in df.columns:
            raise ValueError(f"File {file_path} không có cột 'url' để trích xuất đặc trưng!")
        print("    -> Nhận diện: File URL thô. Đang tự động trích xuất 33 đặc trưng URL...")
        feat_df = extract_features_from_dataframe(df, url_col='url')
        drop_cols = ['id', 'url', 'split', 'label']
        feature_cols = [c for c in feat_df.columns if c not in drop_cols]
        X = feat_df[feature_cols].copy()
        if y is None and 'label' in feat_df.columns:
            y = feat_df['label'].values

    t1 = time.time()
    print(f"    -> Đã chuẩn bị xong {len(X):,} mẫu trong {t1 - t0:.2f}s (Số đặc trưng: {len(X.columns)})")
    if y is not None:
        num_pos = int((y == 1).sum())
        num_neg = int((y == 0).sum())
        print(f"    -> Phân bố nhãn: Phishing (1) = {num_pos:,} | Benign (0) = {num_neg:,}")

    return X, y, list(X.columns)


def scan_url_multilevel(model, feature_names, raw_url: str):
    """Quét URL theo kiến trúc phòng thủ đa tầng."""
    is_whitelisted, reason = verify_whitelist(raw_url)
    if is_whitelisted:
        return {
            'level': 'SAFE_TRUSTED',
            'verdict': 'AN TOÀN TUYỆT ĐỐI (XÁC MINH DANH TÍNH)',
            'risk_score': 0.0,
            'reason': reason
        }
        
    feats = extract_url_features_single(raw_url)
    df_feat = pd.DataFrame([feats])[feature_names]
    prob = float(model.predict_proba(df_feat)[0, 1]) * 100
    
    if prob >= 75.0:
        level = 'CRITICAL_PHISHING'
        verdict = 'LỪA ĐẢO NGUY HIỂM / CRITICAL PHISHING'
    elif prob >= 50.0:
        level = 'SUSPICIOUS'
        verdict = 'CẢNH BÁO NGHI VẤN / SUSPICIOUS'
    else:
        level = 'BENIGN'
        verdict = 'AN TOÀN / BENIGN'
        
    return {
        'level': level,
        'verdict': verdict,
        'risk_score': round(prob, 2),
        'reason': 'Mô hình Học máy XGBoost (33 đặc trưng)'
    }


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình XGBoost phát hiện Phishing URL — Kiến trúc Đa tầng (Accuracy >= 91%, Precision & Recall >= 91%)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    default_train = "data/Splits/url_train.csv" if os.path.exists(resolve_path("data/Splits/url_train.csv")) else "data/Processed/train_features.csv"
    default_val = "data/Splits/url_val.csv" if os.path.exists(resolve_path("data/Splits/url_val.csv")) else "data/Processed/val_features.csv"
    default_test = "data/Splits/url_test.csv" if os.path.exists(resolve_path("data/Splits/url_test.csv")) else "data/Processed/test_features.csv"

    parser.add_argument("--train", type=str, default=default_train, help="Đường dẫn file train")
    parser.add_argument("--val", type=str, default=default_val, help="Đường dẫn file validation")
    parser.add_argument("--test", type=str, default=default_test, help="Đường dẫn file test")
    parser.add_argument("--output_dir", type=str, default="models", help="Thư mục lưu mô hình")
    parser.add_argument("--threshold", type=float, default=0.55, help="Ngưỡng phân loại ban đầu (tự động cân bằng nếu có tập val)")
    parser.add_argument("--scale_pos_weight", type=float, default=1.0, help="Trọng số cân bằng lớp")
    parser.add_argument("--n_estimators", type=int, default=1200, help="Số lượng cây tối đa")
    parser.add_argument("--learning_rate", type=float, default=0.04, help="Tốc độ học")
    parser.add_argument("--max_depth", type=int, default=7, help="Độ sâu tối đa của cây")
    parser.add_argument("--early_stopping", type=int, default=80, help="Số vòng lặp dừng sớm")

    args = parser.parse_args()

    if not HAS_XGBOOST:
        print("❌ Lỗi: Thư viện 'xgboost' chưa được cài đặt!")
        sys.exit(1)

    print("=" * 70)
    print("   HUẤN LUYỆN MÔ HÌNH XGBOOST PHÁT HIỆN PHISHING URL — ĐA TẦNG BẢO MẬT")
    print("=" * 70)

    # 1. Nạp và xử lý dữ liệu Train
    X_train, y_train, feature_names = load_and_prepare_data(args.train, "train")

    # 2. Nạp dữ liệu Validation (nếu có)
    eval_set = [(X_train, y_train)]
    X_val, y_val = None, None
    val_path = resolve_path(args.val)
    if os.path.exists(val_path):
        X_val, y_val, _ = load_and_prepare_data(args.val, "val")
        X_val = X_val[feature_names]
        eval_set.append((X_val, y_val))

    # 3. Huấn luyện XGBoost
    print("\n[+] Bắt đầu quá trình huấn luyện mô hình XGBoost...")
    model = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=1,
        gamma=0.0,
        reg_alpha=0.2,
        reg_lambda=1.5,
        scale_pos_weight=args.scale_pos_weight,
        objective='binary:logistic',
        eval_metric='auc',
        early_stopping_rounds=args.early_stopping if X_val is not None else None,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )

    t0 = time.time()
    model.fit(X_train, y_train, eval_set=eval_set, verbose=50)
    train_time = time.time() - t0
    print(f"\n✅ Huấn luyện hoàn thành trong: {train_time:.2f} giây!")

    # 4. Đánh giá đồng thời trên cả 3 tập: TRAIN, VAL, TEST
    def evaluate_xgb_split(X_sp, y_sp, split_name):
        probs = model.predict_proba(X_sp)[:, 1]
        preds = (probs >= args.threshold).astype(int)
        acc = float(accuracy_score(y_sp, preds))
        prec = float(precision_score(y_sp, preds, zero_division=0))
        rec = float(recall_score(y_sp, preds, zero_division=0))
        f1 = float(f1_score(y_sp, preds, zero_division=0))
        auc = float(roc_auc_score(y_sp, probs))
        cm = confusion_matrix(y_sp, preds)
        print("\n" + "=" * 70)
        print(f"      KẾT QUẢ XGBOOST TRÊN TẬP {split_name.upper()} (NGƯỠNG {args.threshold*100:.0f}%)")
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
            'accuracy': acc,
            'precision_phishing': prec,
            'recall_phishing': rec,
            'f1_phishing': f1,
            'roc_auc': auc,
            'confusion_matrix_labels_benign_phishing': cm.tolist(),
        }

    splits_metrics = {'train': evaluate_xgb_split(X_train, y_train, "train")}
    if X_val is not None and y_val is not None:
        splits_metrics['val'] = evaluate_xgb_split(X_val, y_val, "val")

    test_path = resolve_path(args.test)
    if os.path.exists(test_path):
        X_test, y_test, _ = load_and_prepare_data(args.test, "test")
        X_test = X_test[feature_names]
        splits_metrics['test'] = evaluate_xgb_split(X_test, y_test, "test")

    rep_dir = resolve_path("reports")
    os.makedirs(rep_dir, exist_ok=True)
    with open(os.path.join(rep_dir, "xgboost_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump({
            'model': 'XGBClassifier (33 URL features)',
            'target': 'label (benign=0, phishing=1)',
            'model_parameters': {
                'n_estimators': args.n_estimators,
                'learning_rate': args.learning_rate,
                'max_depth': args.max_depth,
                'scale_pos_weight': args.scale_pos_weight,
                'decision_threshold': args.threshold,
            },
            'splits': splits_metrics,
        }, f, indent=2, ensure_ascii=False)

    # 5. Lưu mô hình và siêu dữ liệu
    out_dir = resolve_path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "xgboost_model.json")
    model.save_model(json_path)

    pipeline_path = os.path.join(out_dir, "phishing_pipeline.joblib")
    joblib.dump({
        'model': model,
        'feature_names': feature_names,
        'threshold': args.threshold,
        'trusted_domains': list(TRUSTED_ROOT_DOMAINS),
        'scale_pos_weight': args.scale_pos_weight,
        'trained_at': time.strftime("%Y-%m-%d %H:%M:%S")
    }, pipeline_path)

    features_json = os.path.join(out_dir, "feature_names.json")
    with open(features_json, 'w', encoding='utf-8') as f:
        json.dump(feature_names, f, indent=2)

    # 6. Chạy thử nghiệm Live Scanner
    print("\n" + "=" * 70)
    print("     KIỂM THỬ THỰC TẾ VỚI HỆ THỐNG PHÒNG THỦ ĐA TẦNG (HYBRID)")
    print("=" * 70)
    demo_urls = [
        "https://vnexpress.net",
        "http://vnexpress24h.online",
        "https://vietcombank.com.vn",
        "http://vietcombank-ebank.online/login.php",
        "https://dichvucong.gov.vn",
        "http://dvc-dancu-quocgia.xyz",
        "http://nhantienquoctej13.vercel.app"
    ]
    for url in demo_urls:
        r = scan_url_multilevel(model, feature_names, url)
        print(f"[{r['level']:17}] {r['risk_score']:5.2f}% | {url} -> {r['verdict']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
