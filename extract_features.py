"""
Script chạy trích xuất đặc trưng cho các file splits:
- data/Splits/url_train.csv -> data/Processed/train_features.csv
- data/Splits/url_val.csv   -> data/Processed/val_features.csv
- data/Splits/url_test.csv  -> data/Processed/test_features.csv
Và tạo thêm file tổng hợp vn_compphish.csv theo đặc tả docs/schema.md
"""

import os
import sys
import time
import pandas as pd

# Thêm thư mục hiện tại vào sys.path để import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.feature_extractor import extract_features_from_dataframe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS_DIR = os.path.join(BASE_DIR, 'data', 'Splits')
OUTPUT_DIR = os.path.join(BASE_DIR, 'data', 'Processed')

os.makedirs(OUTPUT_DIR, exist_ok=True)

splits = {
    'train': ('url_train.csv', 'train_features.csv'),
    'val': ('url_val.csv', 'val_features.csv'),
    'test': ('url_test.csv', 'test_features.csv')
}

all_dfs = []

print("=" * 60)
print("BẮT ĐẦU TRÍCH XUẤT ĐẶC TRƯNG URL (COMPPHISH + EXTENDED)")
print("=" * 60)

for split_name, (in_file, out_file) in splits.items():
    in_path = os.path.join(SPLITS_DIR, in_file)
    out_path = os.path.join(OUTPUT_DIR, out_file)
    
    if not os.path.exists(in_path):
        print(f"[-] Bỏ qua {split_name}: không tìm thấy {in_path}")
        continue
        
    print(f"\n[+] Đang xử lý tập {split_name} ({in_file})...")
    t0 = time.time()
    raw_df = pd.read_csv(in_path, low_memory=False)
    
    # Trích xuất đặc trưng
    feat_df = extract_features_from_dataframe(raw_df, url_col='url')
    
    # Giữ lại cột url và id gốc để tiện tra cứu nếu cần
    feat_df.insert(0, 'url', raw_df['url'].values)
    if 'id' in raw_df.columns:
        feat_df.insert(0, 'id', raw_df['id'].values)
    feat_df['split'] = split_name
    
    # Lưu file
    feat_df.to_csv(out_path, index=False)
    t1 = time.time()
    print(f"    -> Hoàn thành {len(feat_df):,} dòng trong {t1 - t0:.2f}s")
    print(f"    -> Đã lưu tại: {out_path}")
    print(f"    -> Tỷ lệ nhãn: Phishing={feat_df['label'].sum():,} | Benign={len(feat_df) - feat_df['label'].sum():,}")
    
    all_dfs.append(feat_df)

# Tạo file vn_compphish.csv theo đặc tả trong docs/schema.md
if all_dfs:
    print("\n[+] Đang tổng hợp file vn_compphish.csv...")
    full_df = pd.concat(all_dfs, ignore_index=True)
    compphish_path = os.path.join(BASE_DIR, 'data', 'vn_compphish.csv')
    full_df.to_csv(compphish_path, index=False)
    print(f"    -> Đã tạo {compphish_path} (Tổng số {len(full_df):,} URLs)")

print("\n" + "=" * 60)
print("HOÀN TẤT TRÍCH XUẤT ĐẶC TRƯNG THÀNH CÔNG!")
print("=" * 60)

