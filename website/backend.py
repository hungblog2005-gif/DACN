"""Local URL scanning API. Run from any directory with the project Python environment."""
import hashlib
import hmac
import json
import secrets
import sqlite3
import sys
import time
import threading
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_extractor import extract_url_features_single, extract_url_text_signals
from src.train import verify_whitelist
import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack

DB = Path(__file__).with_name("local.sqlite3")

def connect():
    db = sqlite3.connect(DB, timeout=15)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, salt BLOB, hash BLOB);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER, expires REAL);
        CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, user_id INTEGER, url TEXT, score REAL, level TEXT, details TEXT, created REAL);
        """)

def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)

def validate_url(value):
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError("URL không hợp lệ hoặc quá dài.")
    value = value.strip()
    if "://" not in value:
        value = "https://" + value
    p = urlsplit(value)
    if p.scheme.lower() not in ("http", "https") or not p.hostname or p.username or p.password or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("Chỉ hỗ trợ URL HTTP/HTTPS hợp lệ, không chứa thông tin đăng nhập.")
    try:
        p.port
        p.hostname.encode("idna")
    except (ValueError, UnicodeError):
        raise ValueError("Tên miền hoặc cổng không hợp lệ.")
    return value

WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))
if any(not isinstance(v, (int, float)) or not 0 <= v <= 100 for v in WEIGHTS.values()):
    raise ValueError("Model weights must be between 0 and 100.")

def weighted_score(scores):
    total = sum(WEIGHTS.get(s["name"], 0) for s in scores)
    if not total:
        raise RuntimeError("Không có mô hình có trọng số dương.")
    return round(sum(s["probability"] * WEIGHTS.get(s["name"], 0) for s in scores) / total, 2)

scan_lock = threading.Lock()

class Scanner:
    def __init__(self):
        self.artifacts = {}
        self.errors = {}
        self.pho = None
        for name, filename in [("XGBoost","phishing_pipeline.joblib"), ("Random Forest","random_forest.joblib"), ("LightGBM","lightgbm_pipeline.joblib"), ("CatBoost","catboost_pipeline.joblib")]:
            try:
                self.artifacts[name] = joblib.load(ROOT / "models" / filename)
            except Exception as exc:
                self.errors[name] = str(exc)
                print(name, "unavailable:", exc, flush=True)

    def scan(self, url):
        trusted, reason = verify_whitelist(url)
        if trusted:
            return {"score": 0, "level": "low", "trusted": True, "reason": reason, "models": []}
        numeric = extract_url_features_single(url)
        scores, failed = [], list(self.errors)
        for name, artifact in self.artifacts.items():
            try:
                model = artifact["model"]
                if name == "LightGBM":
                    frame = pd.DataFrame([numeric])[artifact["num_feature_names"]]
                    import re
                    cleaned = re.sub(r"^[a-zA-Z]+://", "", url).lower()
                    x = hstack([csr_matrix(frame.values), artifact["vec_char"].transform([cleaned]), artifact["vec_word"].transform([cleaned])]).tocsr()
                else:
                    row = dict(numeric)
                    if name == "CatBoost":
                        row.update(extract_url_text_signals(url))
                    cols = artifact.get("feature_names", artifact.get("feature_columns"))
                    x = pd.DataFrame([row])[cols]
                prob = float(model.predict_proba(x)[0, 1])
                if not 0 <= prob <= 1:
                    raise ValueError("Invalid probability")
                scores.append({"name": name, "probability": round(prob * 100, 2)})
            except Exception as exc:
                print(name, "prediction error:", exc, flush=True)
                failed.append(name)
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            if self.pho is None:
                path = ROOT / "models/phoBERT_output/model"
                tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
                model.eval()
                self.pho = tokenizer, model
            tokenizer, model = self.pho
            inputs = tokenizer(url, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                prob = float(torch.softmax(model(**inputs).logits, dim=-1)[0, 1])
            scores.append({"name": "PhoBERT", "probability": round(prob * 100, 2)})
        except Exception as exc:
            print("PhoBERT unavailable:", exc, flush=True)
            failed.append("PhoBERT")
        if not scores:
            raise RuntimeError("Không có mô hình khả dụng.")
        score = weighted_score(scores)
        return {"score": score, "level": "low" if score < 50 else "suspicious" if score < 75 else "high", "trusted": False, "models": scores, "unavailable": failed}

scanner = None

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, cookie=None):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def user(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            token = cookie["session"].value
        except Exception:
            return None
        with connect() as db:
            row = db.execute("SELECT users.id,email FROM sessions JOIN users ON users.id=sessions.user_id WHERE token=? AND expires>?", (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
        return dict(row) if row else None

    def do_GET(self):
        user = self.user()
        if self.path == "/me":
            return self.reply(200, {"user": user})
        if self.path == "/history":
            if not user:
                return self.reply(401, {"error": "Vui lòng đăng nhập."})
            with connect() as db:
                rows = db.execute("SELECT * FROM scans WHERE user_id=? ORDER BY id DESC LIMIT 100", (user["id"],)).fetchall()
            return self.reply(200, {"history": [{"id": r["id"], "url": r["url"], "score": r["score"], "level": r["level"], "created": r["created"], "details": json.loads(r["details"])} for r in rows]})
        self.reply(404, {"error": "Không tìm thấy."})

    def do_POST(self):
        global scanner
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Yêu cầu JSON."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("Dữ liệu không hợp lệ.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Dữ liệu không hợp lệ.")
            if self.path in ("/register", "/login"):
                email = str(data.get("email", "")).strip().lower()
                password = data.get("password", "")
                if "@" not in email or len(email) > 254 or not isinstance(password, str) or not 8 <= len(password) <= 128:
                    raise ValueError("Nhập email và mật khẩu từ 8 đến 128 ký tự.")
                with connect() as db:
                    if self.path == "/register":
                        salt = secrets.token_bytes(16)
                        try:
                            db.execute("INSERT INTO users(email,salt,hash) VALUES(?,?,?)", (email, salt, password_hash(password, salt)))
                        except sqlite3.IntegrityError:
                            return self.reply(409, {"error": "Email đã tồn tại."})
                    row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
                    if not row or not hmac.compare_digest(row["hash"], password_hash(password, row["salt"])):
                        return self.reply(401, {"error": "Email hoặc mật khẩu không đúng."})
                    token = secrets.token_urlsafe(32)
                    db.execute("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), row["id"], time.time()+86400))
                return self.reply(200, {"user": {"id": row["id"], "email": email}}, "session="+token+"; HttpOnly; SameSite=Strict; Path=/; Max-Age=86400")
            if self.path == "/logout":
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
                with connect() as db:
                    if "session" in cookie:
                        db.execute("DELETE FROM sessions WHERE token=?", (hashlib.sha256(cookie["session"].value.encode()).hexdigest(),))
                return self.reply(200, {}, "session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
            user = self.user()
            if not user:
                return self.reply(401, {"error": "Vui lòng đăng nhập."})
            if self.path == "/scan":
                url = validate_url(data.get("url"))
                with scan_lock:
                    if scanner is None:
                        scanner = Scanner()
                    result = scanner.scan(url)
                with connect() as db:
                    db.execute("INSERT INTO scans(user_id,url,score,level,details,created) VALUES(?,?,?,?,?,?)", (user["id"],url,result["score"],result["level"],json.dumps(result),time.time()))
                return self.reply(200, {"url": url, **result})
            self.reply(404, {"error": "Không tìm thấy."})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.reply(400, {"error": str(exc)})
        except Exception as exc:
            print("API error:", exc, flush=True)
            self.reply(500, {"error": "Không thể phân tích URL. Kiểm tra mô hình và nhật ký backend."})

if __name__ == "__main__":
    init_db()
    print("API listening on http://127.0.0.1:8000", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
