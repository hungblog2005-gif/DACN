# Hướng Dẫn Huấn Luyện Mô Hình XGBoost Phát Hiện Phishing URL Trên Google Colab

Tài liệu này cung cấp toàn bộ hướng dẫn, giải thích kỹ thuật và các bước thực hành để bạn huấn luyện mô hình **XGBoost** trên tập dữ liệu `url_train.csv` (thuộc bộ dữ liệu PhishVN) trên môi trường **Google Colab**.

---

## 1. Tổng Quan Dữ Liệu & Bài Toán

Bộ dữ liệu tại `data/Splits/` gồm 3 tập được chia theo phương pháp **Group-aware Temporal Split** (nhóm theo tên miền có thể đăng ký - registrable domain và chia theo thời gian để phản ánh sự trôi dạt dữ liệu trong thực tế):

| Tập dữ liệu | File gốc | Số lượng URL | Phishing (Nhãn 1) | Benign (Nhãn 0) |
|---|---|---|---|---|
| **Train** | `url_train.csv` | 36,909 | 25,905 (70.19%) | 11,004 (29.81%) |
| **Validation** | `url_val.csv` | 7,266 | 5,705 (78.52%) | 1,561 (21.48%) |
| **Test** | `url_test.csv` | 8,941 | 5,096 (57.00%) | 3,845 (43.00%) |
| **Tổng cộng** | `vn_compphish.csv` | 53,116 | 36,706 | 16,410 |

---

## 2. ⚠️ Lưu Ý Cốt Lõi: Ngăn Chặn Rò Rỉ Dữ Liệu (Anti-Data Leakage)

Trong file `url_train.csv` có các cột siêu dữ liệu (provenance/metadata):
- `source`: Nguồn thu thập (`chongluadao`, `tinnhiemmang`, `tranco`, `tinnhiem_web`,...).
- `label_source`, `status`, `tier`, `rank`, `collected_at`, `scraped_at`.

### Tại sao tuyệt đối KHÔNG được đưa các cột này vào mô hình huấn luyện?
- Qua phân tích ma trận dữ liệu: Nguồn `tranco` chứa 100% URL lành tính, trong khi nguồn `chongluadao` chứa 100% URL lừa đảo.
- Nếu đưa cột `source` vào, thuật toán XGBoost sẽ dùng `source` làm điều kiện rẽ nhánh đầu tiên và đạt độ chính xác 100% (học vẹt).
- Tuy nhiên, khi hệ thống hoạt động thực tế (Inference trên một URL bất kỳ người dùng nhập vào), hệ thống **hoàn toàn không thể biết URL đó đến từ nguồn nào**. Mô hình bị rò rỉ sẽ sụp đổ và không thể dự đoán được.

✅ **Giải pháp chuẩn:** Hệ thống trích xuất đặc trưng thuần túy từ **cấu trúc cú pháp của URL** (độ dài, thành phần domain/path/query, số lượng ký tự số, ký tự đặc biệt, Shannon entropy, danh sách TLD rủi ro cao, từ khóa giả mạo ngân hàng/dịch vụ công).

---

## 3. Hệ Thống Đặc Trưng Được Trích Xuất (26 Features)

Bộ trích xuất được tích hợp trong file `src/feature_extractor.py` và nhúng trực tiếp trong Colab Notebook, bao gồm:

### 3.1. 21 Đặc Trưng Chuẩn CompPhish (Theo `docs/schema.md`)
1. `url_len`: Tổng độ dài URL (đã loại bỏ scheme `http://` hay `https://`).
2. `dom_len`: Độ dài tên miền (domain).
3. `is_ip`: Kiểm tra domain có phải là địa chỉ IP thô (IPv4) hay không (0 hoặc 1).
4. `tld_len`: Độ dài phần mở rộng tên miền (TLD - ví dụ: `.com` = 3, `.online` = 6).
5. `subdom_cnt`: Số lượng subdomain.
6. `letter_cnt`: Số lượng chữ cái (a-z, A-Z).
7. `digit_cnt`: Số lượng chữ số (0-9).
8. `special_cnt`: Số lượng ký tự đặc biệt.
9. `eq_cnt`: Số lượng dấu `=`.
10. `qm_cnt`: Số lượng dấu `?`.
11. `amp_cnt`: Số lượng dấu `&`.
12. `dot_cnt`: Số lượng dấu chấm `.`.
13. `dash_cnt`: Số lượng dấu gạch ngang `-`.
14. `under_cnt`: Số lượng dấu gạch dưới `_`.
15. `letter_ratio`: Tỷ lệ chữ cái trên toàn bộ URL.
16. `digit_ratio`: Tỷ lệ chữ số trên toàn bộ URL.
17. `spec_ratio`: Tỷ lệ ký tự đặc biệt.
18. `slash_cnt`: Số lượng dấu `/`.
19. `entropy`: Độ hỗn loạn thông tin Shannon Entropy (URL lừa đảo thường có chuỗi ký tự ngẫu nhiên, entropy cao).
20. `path_len`: Độ dài phần đường dẫn (path).
21. `query_len`: Độ dài phần tham số truy vấn (query string).

### 3.2. 5 Đặc Trưng Mở Rộng Chống Phishing (Extended Phishing Signals)
22. `has_at`: Ký tự `@` (kỹ thuật URL obfuscation để đánh lừa người dùng).
23. `dom_dash_cnt`: Số lượng dấu gạch ngang trong chính Domain (kỹ thuật giả mạo rất phổ biến: `vietcombank-ebank`, `dvc-gov`).
24. `suspicious_tld`: Cờ nhận diện các TLD giá rẻ, tỷ lệ lạm dụng cao (`.top`, `.xyz`, `.icu`, `.vip`, `.tk`, `.site`, `.online`,...).
25. `is_punycode`: Cờ nhận diện tấn công giả mạo ký tự tương tự (Homograph Attack với `xn--`).
26. `keyword_cnt`: Tần suất xuất hiện các từ khóa nhạy cảm thường bị mạo danh tại Việt Nam (`vcb`, `bidv`, `mbbank`, `chinhphu`, `dvc`, `login`, `xacnhan`, `otp`, `nhantien`, `hoan-tien`,...).

---

## 4. Các Bước Chạy Trên Google Colab

### Bước 1: Mở Google Colab
1. Truy cập [Google Colaboratory](https://colab.research.google.com/).
2. Chọn **Upload** (Tải lên) và chọn file `DACN_Train_XGBoost_Colab.ipynb` từ thư mục dự án của bạn.

### Bước 2: Tải Dữ Liệu Lên Colab
Bạn có thể chọn 1 trong 2 cách sau:

#### Cách 1: Tải trực tiếp (Nhanh nhất)
1. Ở bảng điều khiển bên trái của Colab, nhấn vào biểu tượng **Thư mục (Files)**.
2. Tạo thư mục `data/Splits` hoặc kéo thả trực tiếp 3 file:
   - `url_train.csv`
   - `url_val.csv`
   - `url_test.csv`
   *(Hoặc kéo thả file `data.zip` rồi chạy `!unzip data.zip`)*.

#### Cách 2: Sử dụng Google Drive
1. Tải thư mục `DACN` lên Google Drive của bạn.
2. Trong Notebook, bỏ comment dòng:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Notebook sẽ tự động tìm thấy các file dữ liệu trong Drive.

### Bước 3: Chạy Toàn Bộ Notebook
Nhấn **Runtime** -> **Run all** (hoặc `Ctrl + F9`).

Notebook sẽ lần lượt thực hiện tự động:
1. Cài đặt các thư viện cần thiết (`xgboost`, `shap`, `seaborn`,...).
2. Đọc dữ liệu và trích xuất 26 đặc trưng với thanh tiến trình trực quan (`tqdm`).
3. Tính toán trọng số mất cân bằng:
   $$\text{scale\_pos\_weight} = \frac{\text{Count}(\text{Benign})}{\text{Count}(\text{Phishing})} \approx 0.4248$$
4. Khởi tạo và huấn luyện mô hình **XGBoost Classifier** với kỹ thuật `early_stopping_rounds=30`.
5. Vẽ biểu đồ học tập (Learning Curves: Train LogLoss vs Val LogLoss).
6. Đánh giá toàn diện trên tập Validation và tập Test độc lập:
   - **Classification Report** (Precision, Recall, F1-Score).
   - **Confusion Matrix** (Ma trận nhầm lẫn dạng Heatmap).
   - **Đường cong ROC và PR (Precision-Recall)**.
7. Tối ưu hóa ngưỡng quyết định (Threshold Tuning) để tối đa hóa F1-Score.
8. Trực quan hóa mức độ quan trọng của đặc trưng (**Feature Importance Gain**) và phân tích **SHAP Beeswarm Plot**.
9. Xuất mô hình chuẩn:
   - `xgboost_phishing_model.json`
   - `phishing_pipeline.joblib`
   - `feature_names.json`
10. Chạy demo quét URL thời gian thực trên các URL thực tế.

---

## 5. Cấu Trúc Các Tệp Tin Đã Được Khởi Tạo Trong Dự Án

```
DACN/
│
├── DACN_Train_XGBoost_Colab.ipynb   <-- Notebook hoàn chỉnh tải lên Colab chạy 1 chạm
├── COLAB_GUIDE.md                   <-- Tài liệu hướng dẫn này
├── extract_features.py              <-- Script chạy trích xuất đặc trưng offline
│
├── data/
│   ├── Splits/
│   │   ├── url_train.csv            <-- Tập huấn luyện gốc (36,909 mẫu)
│   │   ├── url_val.csv              <-- Tập kiểm định gốc (7,266 mẫu)
│   │   └── url_test.csv             <-- Tập kiểm tra gốc (8,941 mẫu)
│   ├── Processed/                   <-- Dữ liệu đã trích xuất sẵn 26 đặc trưng
│   │   ├── train_features.csv
│   │   ├── val_features.csv
│   │   └── test_features.csv
│   ├── vn_compphish.csv             <-- Toàn bộ 53,116 mẫu theo chuẩn CompPhish
│   ├── abuse_type.csv
│   └── dataset_url.csv
│
├── docs/
│   └── schema.md                    <-- Đặc tả cấu trúc và quy tắc phân chia tập dữ liệu
│
└── src/
    ├── feature_extractor.py         <-- Module trích xuất đặc trưng dùng chung
    └── train.py                     <-- Script huấn luyện mô hình bằng Command Line
```

---

## 6. Hướng Dẫn Tải và Đóng Gói Lên Colab Nhanh

Nếu bạn muốn đóng gói toàn bộ thư mục dữ liệu thành 1 file zip để tải lên Colab trong vài giây, hãy mở PowerShell tại thư mục `DACN` và chạy:
```powershell
Compress-Archive -Path data, src, DACN_Train_XGBoost_Colab.ipynb -DestinationPath DACN_Colab_Package.zip
```
Sau đó chỉ cần kéo thả file `DACN_Colab_Package.zip` vào Colab và chạy:
```python
!unzip -q DACN_Colab_Package.zip
```
Mọi cấu trúc thư mục sẽ sẵn sàng 100% để huấn luyện ngay lập tức!

