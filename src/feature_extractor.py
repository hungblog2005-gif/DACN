"""
Module trích xuất đặc trưng URL (URL Feature Extractor) — Phiên bản Cải Tiến (Enhanced 33 Features)
Bao gồm:
- 21 đặc trưng chuẩn CompPhish (schema.md)
- 5 đặc trưng tín hiệu lừa đảo cơ bản (suspicious_tld, has_at, keyword_cnt, dom_dash_cnt, is_punycode)
- 7 đặc trưng nâng cao chống False Positive và phát hiện thủ đoạn tinh vi (is_gov, is_edu, is_vn_tld, fake_tld_domain, dom_digit_ratio, vowel_ratio, max_consecutive_digits)
"""

import math
import re
from urllib.parse import unquote, urlparse
import pandas as pd
import numpy as np

# Danh sách TLD có tỷ lệ lạm dụng (scam/phishing) cao
SUSPICIOUS_TLDS = {
    'top', 'xyz', 'icu', 'vip', 'tk', 'ml', 'ga', 'cf', 'gq', 'work', 
    'loan', 'click', 'site', 'online', 'fun', 'buzz', 'cc', 'rest', 
    'fit', 'cfd', 'sbs', 'monster', 'hair', 'pw', 'space', 'quest'
}

# Các từ khóa nhạy cảm thường xuất hiện trong các chiến dịch phishing tại VN
SENSITIVE_KEYWORDS = [
    'login', 'log-in', 'signin', 'sign-in', 'verify', 'verification', 
    'xac-nhan', 'xacnhan', 'otp', 'baomat', 'chinhphu', 'dvc', 'congan', 
    'thue', 'vcb', 'vietcombank', 'mbbank', 'bidv', 'techcombank', 
    'agribank', 'viettel', 'vnpost', 'shopee', 'lazada', 'tiki', 
    'hoan-tien', 'nhantien', 'quatang', 'trungthuong', 'ebank', 
    'ibanking', 'taikhoan', 'security', 'account', 'update'
]

IP_REGEX = re.compile(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$')
VOWELS = set('aeiouAEIOU')


def calculate_entropy(text: str) -> float:
    """Tính toán Shannon Entropy của chuỗi ký tự."""
    if not text:
        return 0.0
    length = len(text)
    char_counts = {}
    for c in text:
        char_counts[c] = char_counts.get(c, 0) + 1
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in char_counts.values())


def normalize_url_for_features(raw_url: str) -> str:
    """
    Chuẩn hóa URL trước khi trích xuất đặc trưng để loại bỏ collection artefacts:
    - Bỏ scheme (http://, https://...)
    - Giải mã phần trăm (%C3%A1 -> á)
    - Bỏ tiền tố www. để tránh thiên lệch nguồn dữ liệu (chongluadao vs tranco)
    """
    u = str(raw_url).strip() if raw_url is not None else ''
    u = re.sub(r'^[a-zA-Z]+://', '', u)
    u = unquote(u)
    u = re.sub(r'^www\.', '', u, flags=re.IGNORECASE)
    return u


def extract_url_features_single(raw_url: str) -> dict:
    """
    Trích xuất vector 33 đặc trưng từ 1 URL duy nhất.
    """
    # 1. Chuẩn hóa URL (bỏ scheme, giải mã %XX, bỏ tiền tố www.)
    scheme_stripped = normalize_url_for_features(raw_url)
    
    # 2. Phân tích thành phần URL
    parsed = urlparse('http://' + scheme_stripped)
    domain = parsed.netloc.lower() or ''
    if not domain and scheme_stripped:
        parts = scheme_stripped.split('/', 1)
        domain = parts[0].lower()
        path = '/' + parts[1] if len(parts) > 1 else ''
        query = parsed.query or ''
    else:
        path = parsed.path or ''
        query = parsed.query or ''
        
    dom_parts = domain.split('.')
    tld = dom_parts[-1] if len(dom_parts) > 1 else ''
    subdom_cnt = max(0, len(dom_parts) - 2)
    is_ip = 1 if IP_REGEX.match(domain.split(':')[0]) else 0
    
    url_len = len(scheme_stripped)
    dom_len = len(domain)
    tld_len = len(tld)
    path_len = len(path)
    query_len = len(query)
    
    # Đếm ký tự
    letter_cnt = sum(c.isalpha() for c in scheme_stripped)
    digit_cnt = sum(c.isdigit() for c in scheme_stripped)
    special_cnt = url_len - (letter_cnt + digit_cnt)
    
    dom_digit_cnt = sum(c.isdigit() for c in domain)
    dom_digit_ratio = dom_digit_cnt / dom_len if dom_len > 0 else 0.0
    
    vowel_cnt = sum(1 for c in scheme_stripped if c in VOWELS)
    vowel_ratio = vowel_cnt / letter_cnt if letter_cnt > 0 else 0.0
    
    eq_cnt = scheme_stripped.count('=')
    qm_cnt = scheme_stripped.count('?')
    amp_cnt = scheme_stripped.count('&')
    dot_cnt = scheme_stripped.count('.')
    dash_cnt = scheme_stripped.count('-')
    dom_dash_cnt = domain.count('-')
    under_cnt = scheme_stripped.count('_')
    slash_cnt = scheme_stripped.count('/')
    has_at = 1 if '@' in scheme_stripped else 0
    
    # Tỷ lệ ký tự
    letter_ratio = letter_cnt / url_len if url_len > 0 else 0.0
    digit_ratio = digit_cnt / url_len if url_len > 0 else 0.0
    spec_ratio = special_cnt / url_len if url_len > 0 else 0.0
    
    # Entropy
    entropy = calculate_entropy(scheme_stripped)
    
    # TLD & Từ khóa nhạy cảm
    suspicious_tld_flag = 1 if tld in SUSPICIOUS_TLDS else 0
    is_punycode = 1 if 'xn--' in domain else 0
    keyword_cnt = sum(1 for kw in SENSITIVE_KEYWORDS if kw in scheme_stripped.lower())
    
    # Đặc trưng nâng cao (Advanced signals chống False Positive)
    is_gov = 1 if (domain.endswith('.gov.vn') or domain.endswith('.gov')) else 0
    is_edu = 1 if (domain.endswith('.edu.vn') or domain.endswith('.edu')) else 0
    is_vn_tld = 1 if domain.endswith('.vn') else 0
    fake_tld_domain = 1 if ('.com.' in domain or '.edu.' in domain or '.gov.' in domain or '.vn.' in domain) else 0
    
    digit_runs = re.findall(r'\d+', scheme_stripped)
    max_consecutive_digits = max([len(r) for r in digit_runs], default=0)
    
    return {
        # --- 21 CompPhish Features ---
        'url_len': url_len,
        'dom_len': dom_len,
        'is_ip': is_ip,
        'tld_len': tld_len,
        'subdom_cnt': subdom_cnt,
        'letter_cnt': letter_cnt,
        'digit_cnt': digit_cnt,
        'special_cnt': special_cnt,
        'eq_cnt': eq_cnt,
        'qm_cnt': qm_cnt,
        'amp_cnt': amp_cnt,
        'dot_cnt': dot_cnt,
        'dash_cnt': dash_cnt,
        'under_cnt': under_cnt,
        'letter_ratio': round(letter_ratio, 4),
        'digit_ratio': round(digit_ratio, 4),
        'spec_ratio': round(spec_ratio, 4),
        'slash_cnt': slash_cnt,
        'entropy': round(entropy, 4),
        'path_len': path_len,
        'query_len': query_len,
        
        # --- Extended Phishing Signals ---
        'has_at': has_at,
        'dom_dash_cnt': dom_dash_cnt,
        'suspicious_tld': suspicious_tld_flag,
        'is_punycode': is_punycode,
        'keyword_cnt': keyword_cnt,
        
        # --- Advanced Enhancements (Giảm False Positive & Cân bằng Precision/Recall) ---
        'is_gov': is_gov,
        'is_edu': is_edu,
        'is_vn_tld': is_vn_tld,
        'fake_tld_domain': fake_tld_domain,
        'dom_digit_ratio': round(dom_digit_ratio, 4),
        'vowel_ratio': round(vowel_ratio, 4),
        'max_consecutive_digits': max_consecutive_digits
    }


def extract_features_from_dataframe(df: pd.DataFrame, url_col: str = 'url') -> pd.DataFrame:
    """
    Trích xuất vector đặc trưng cho toàn bộ DataFrame.
    """
    features = [extract_url_features_single(u) for u in df[url_col]]
    feat_df = pd.DataFrame(features)
    
    if 'label' in df.columns:
        # Chuẩn hóa nhãn: phishing -> 1, benign -> 0
        feat_df['label'] = df['label'].apply(lambda x: 1 if str(x).strip().lower() == 'phishing' else 0)
        
    return feat_df


def extract_url_text_signals(raw_url: str) -> dict:
    """
    Trích xuất đặc trưng phân loại (tld) và văn bản (url_tokens, dom_ngrams)
    từ chuỗi URL gốc để khai thác sức mạnh xử lý text/categorical của CatBoost.
    """
    scheme_stripped = normalize_url_for_features(raw_url).lower()
    parsed = urlparse('http://' + scheme_stripped)
    domain = parsed.netloc or (scheme_stripped.split('/')[0] if scheme_stripped else '')
    parts = domain.split('.')
    tld = parts[-1] if len(parts) > 1 and parts[-1] else 'none'

    tokens = [t for t in re.split(r'[^a-z0-9]+', scheme_stripped) if t]
    url_tokens = ' '.join(tokens) if tokens else 'empty'

    clean_dom = f'^{domain}$'
    ngrams = [
        clean_dom[i:i + n]
        for n in (3, 4)
        for i in range(max(0, len(clean_dom) - n + 1))
    ]
    dom_ngrams = ' '.join(ngrams) if ngrams else 'empty'

    return {
        'tld': tld,
        'url_tokens': url_tokens,
        'dom_ngrams': dom_ngrams,
    }


def extract_catboost_features_from_dataframe(df: pd.DataFrame, url_col: str = 'url') -> pd.DataFrame:
    """
    Trích xuất đồng thời 33 đặc trưng số và 3 đặc trưng categorical/text cho CatBoost.
    """
    feat_df = extract_features_from_dataframe(df, url_col=url_col)
    text_records = [extract_url_text_signals(u) for u in df[url_col]]
    text_df = pd.DataFrame(text_records)
    for col in ('tld', 'url_tokens', 'dom_ngrams'):
        feat_df[col] = text_df[col].values
    return feat_df

