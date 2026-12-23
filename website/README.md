# PhishGuard
Giao diện Next.js và API Python chạy cục bộ.

## Chạy
Từ thư mục gốc dự án, mở hai terminal:

1. `.\.venv\Scripts\python.exe website\backend.py`
2. `cd website`, sau đó `npm install` và `npm run dev`.
3. Mở http://localhost:3000, đăng ký tài khoản rồi kiểm tra URL.

Python cần pandas, numpy, scipy, joblib, scikit-learn, xgboost, lightgbm, catboost, torch, transformers và sentencepiece. Dùng môi trường .venv đã có. Các model được đọc từ thư mục models. PhoBERT được tải từ đĩa khi cần nên lần quét đầu có thể lâu.

## Cách hoạt động
API kiểm tra định dạng và danh sách tên miền uy tín. URL ngoài danh sách được trích đặc trưng và đưa vào các mô hình. LightGBM dùng TF-IDF đã lưu, CatBoost dùng đặc trưng văn bản, PhoBERT dùng tokenizer đã lưu. Điểm là trung bình xác suất của các mô hình chạy thành công (trọng số cấu hình trong weights.json, mặc định bằng nhau). Mô hình lỗi được báo trong kết quả. Ngưỡng 50% và 75% theo sơ đồ. Lịch sử và tài khoản lưu trong website/local.sqlite3.

## Phạm vi
Bản chạy cục bộ dùng SQLite và cookie phiên. Trước khi triển khai công khai cần HTTPS với cookie Secure, giới hạn tốc độ, bảo vệ CSRF, quản lý bí mật và kiểm định trọng số trên tập validation. API chỉ phân tích chuỗi, không tải URL đích. Danh sách uy tín có thể bỏ qua URL độc hại trên tên miền hợp lệ, vì vậy cần đánh giá lại chính sách này trước khi dùng thực tế.
