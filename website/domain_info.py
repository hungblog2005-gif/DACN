"""Safe, parallel domain/IP/RDAP/page-metadata inspection for PhishGuard.

Uses only Python stdlib so no extra packages are required.
Blocks private/loopback/reserved IPs to prevent SSRF and enforces short timeouts.
"""

from __future__ import annotations

import base64
import html
import ipaddress
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)

USER_AGENT = "PhishGuard-Inspector/1.0 (+local-security-tool)"
MAX_HTML_BYTES = 128 * 1024
MULTI_PART_TLDS = {
    "com.vn", "net.vn", "org.vn", "gov.vn", "edu.vn", "ac.vn", "info.vn", "pro.vn",
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "co.jp", "com.sg",
}


def extract_registrable_domain(hostname: str) -> str:
    host = hostname.lower().strip(".").removeprefix("www.")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    tail2 = ".".join(parts[-2:])
    if tail2 in MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def is_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def resolve_ip(hostname: str) -> tuple[str | None, list[str]]:
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        ips = []
        for info in infos:
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
        ipv4 = next((ip for ip in ips if ":" not in ip), None)
        primary = ipv4 or (ips[0] if ips else None)
        return primary, ips[:6]
    except socket.gaierror:
        return None, []


def _fetch_json(url: str, timeout: float = 3.5) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read(64 * 1024).decode("utf-8", errors="replace"))
    except Exception:
        return None


def lookup_ip_geo(ip: str | None) -> dict:
    if not ip:
        return {"available": False, "error": "Không phân giải được IP"}
    if not is_public_ip(ip):
        return {"available": False, "error": "Địa chỉ IP nội bộ/đặc biệt"}

    data = _fetch_json(f"https://ipwho.is/{ip}", timeout=3.5)
    if data and data.get("success") is True:
        conn = data.get("connection") or {}
        parts = [p for p in (data.get("city"), data.get("region"), data.get("country")) if p]
        return {
            "available": True,
            "location": ", ".join(parts) or None,
            "country": data.get("country"),
            "country_code": data.get("country_code"),
            "region": data.get("region"),
            "city": data.get("city"),
            "isp": conn.get("isp") or conn.get("org"),
            "asn": f"AS{conn['asn']}" if conn.get("asn") else None,
        }
    return {"available": False, "error": "Không lấy được vị trí IP"}


def lookup_rdap(domain: str) -> dict:
    try:
        ipaddress.ip_address(domain)
        return {"available": False, "error": "URL dùng địa chỉ IP trực tiếp"}
    except ValueError:
        pass

    data = _fetch_json(f"https://rdap.org/domain/{domain}", timeout=4.0)
    if not data:
        return {"available": False, "error": "Không có dữ liệu RDAP/WHOIS công khai cho tên miền này"}

    events = {}
    for ev in data.get("events") or []:
        action = ev.get("eventAction")
        date = ev.get("eventDate")
        if action and date and action not in events:
            events[action] = date

    registrar = None
    for ent in data.get("entities") or []:
        roles = [r.lower() for r in (ent.get("roles") or [])]
        if "registrar" in roles:
            vcard = ent.get("vcardArray")
            if isinstance(vcard, list) and len(vcard) == 2:
                for field in vcard[1]:
                    if isinstance(field, list) and len(field) >= 4 and field[0] == "fn":
                        registrar = str(field[3])
                        break
            if not registrar and ent.get("handle"):
                registrar = str(ent["handle"])
            break

    return {
        "available": True,
        "domain": data.get("ldhName") or domain,
        "registered_at": events.get("registration"),
        "expires_at": events.get("expiration"),
        "updated_at": events.get("last changed"),
        "registrar": registrar,
        "status": (data.get("status") or [])[:3],
    }


def inspect_ssl(hostname: str, timeout: float = 3.0) -> dict:
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((hostname, 443), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
        issuer_parts = dict(x[0] for x in cert.get("issuer", ()))
        return {
            "valid": True,
            "issuer": issuer_parts.get("organizationName") or issuer_parts.get("commonName"),
            "expires_at": cert.get("notAfter"),
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)[:120]}


def _extract_meta(raw_html: str) -> tuple[str | None, str | None]:
    title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL)
    title = None
    if title_match:
        title = re.sub(r"\s+", " ", html.unescape(title_match.group(1))).strip()[:200]

    desc = None
    for pat in (
        r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']',
        r'<meta[^>]+content=["\'](.*?)["\'][^>]+name=["\']description["\']',
        r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\'](.*?)["\']',
    ):
        m = re.search(pat, raw_html, flags=re.IGNORECASE | re.DOTALL)
        if m:
            desc = re.sub(r"\s+", " ", html.unescape(m.group(1))).strip()[:300]
            break
    return title, desc


SENSITIVE_CONTENT_TERMS = (
    "đăng nhập", "mật khẩu", "password", "otp", "mã xác thực", "xác nhận tài khoản",
    "chuyển khoản", "số thẻ", "cvv", "cccd", "chứng minh nhân dân", "cmnd",
    "verify account", "sign in", "bank account", "credit card",
)


def _analyze_html_content(raw_html: str) -> dict:
    lower = raw_html.lower()
    forms_cnt = len(re.findall(r"<form\b", lower))
    password_inputs = len(re.findall(r'<input[^>]+type=["\']?password["\']?', lower))
    email_inputs = len(re.findall(r'<input[^>]+type=["\']?email["\']?', lower))
    img_cnt = len(re.findall(r"<img\b", lower))
    links_cnt = len(re.findall(r"<a\b[^>]+href=", lower))
    iframe_cnt = len(re.findall(r"<iframe\b", lower))

    visible_text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    visible_text = html.unescape(re.sub(r"<[^>]+>", " ", visible_text))
    visible_text = re.sub(r"\s+", " ", visible_text).strip()
    text_lower = visible_text.lower()
    matched_terms = [t for t in SENSITIVE_CONTENT_TERMS if t in text_lower]

    has_login_or_otp = password_inputs > 0 or ("otp" in matched_terms) or ("số thẻ" in matched_terms) or ("cvv" in matched_terms)
    if has_login_or_otp:
        content_level = "high"
        content_verdict = "Có biểu mẫu yêu cầu thông tin nhạy cảm (mật khẩu / OTP / thẻ) — cần kiểm tra kỹ tên miền."
    elif forms_cnt > 0 and matched_terms:
        content_level = "suspicious"
        content_verdict = "Có biểu mẫu và một số từ khóa nhạy cảm trong nội dung trang."
    elif forms_cnt == 0 and password_inputs == 0 and not matched_terms:
        content_level = "low"
        content_verdict = "Không phát hiện form đăng nhập, ô mật khẩu hay từ khóa thu thập thông tin — giống trang thông tin/sản phẩm bình thường."
    else:
        content_level = "low"
        content_verdict = "Không phát hiện ô nhập mật khẩu/OTP. Chưa thấy dấu hiệu thu thập tài khoản trong HTML."

    return {
        "forms_cnt": forms_cnt,
        "password_inputs": password_inputs,
        "email_inputs": email_inputs,
        "img_cnt": img_cnt,
        "links_cnt": links_cnt,
        "iframe_cnt": iframe_cnt,
        "sensitive_terms": matched_terms[:8],
        "snippet": visible_text[:280] if visible_text else None,
        "content_level": content_level,
        "content_verdict": content_verdict,
    }


def inspect_page(url: str, timeout: float = 4.0) -> dict:
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host:
        return {"available": False, "error": "Hostname không hợp lệ"}

    primary_ip, _ = resolve_ip(host)
    if not primary_ip or not is_public_ip(primary_ip):
        return {"available": False, "error": "Bỏ qua truy cập (IP không công khai hoặc không phân giải được)"}

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.5"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            content_type = resp.headers.get("Content-Type", "")
            body = resp.read(MAX_HTML_BYTES)
            text = body.decode("utf-8", errors="replace")
            is_html = "html" in content_type.lower() or "<title" in text.lower()
            title, desc = _extract_meta(text) if is_html else (None, None)
            content_check = _analyze_html_content(text) if is_html else None
            return {
                "available": True,
                "status_code": resp.status,
                "content_type": content_type.split(";")[0].strip(),
                "final_url": final_url,
                "redirected": final_url.rstrip("/") != url.rstrip("/"),
                "title": title,
                "description": desc,
                "content_check": content_check,
            }
    except urllib.error.HTTPError as exc:
        return {
            "available": True,
            "status_code": exc.code,
            "error": f"HTTP {exc.code}",
            "title": None,
            "description": None,
        }
    except Exception as exc:
        return {"available": False, "error": f"Không truy cập được trang ({type(exc).__name__})"}


def gather_domain_info(url: str) -> dict:
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    registrable = extract_registrable_domain(hostname)
    primary_ip, all_ips = resolve_ip(hostname)

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_geo = pool.submit(lookup_ip_geo, primary_ip)
        f_rdap = pool.submit(lookup_rdap, registrable)
        f_page = pool.submit(inspect_page, url)
        f_ssl = pool.submit(inspect_ssl, hostname) if primary_ip and is_public_ip(primary_ip) else None

        geo = f_geo.result()
        rdap = f_rdap.result()
        page = f_page.result()
        ssl_info = f_ssl.result() if f_ssl is not None else {"valid": False, "error": "Không có IP công khai"}

    return {
        "hostname": hostname,
        "registrable_domain": registrable,
        "ip": primary_ip,
        "all_ips": all_ips,
        "geo": geo,
        "whois": rdap,
        "ssl": ssl_info,
        "page": page,
    }


def _find_browser() -> str | None:
    for candidate in BROWSER_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    for cmd in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


def capture_screenshot(url: str, timeout: float = 15.0) -> dict:
    """Chụp ảnh màn hình an toàn bằng Chrome/Edge headless (hồ sơ tạm cô lập)."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host:
        return {"available": False, "error": "Hostname không hợp lệ"}

    primary_ip, _ = resolve_ip(host)
    if not primary_ip or not is_public_ip(primary_ip):
        return {"available": False, "error": "Từ chối chụp (IP không công khai hoặc không phân giải được)"}

    browser = _find_browser()
    if not browser:
        return {"available": False, "error": "Không tìm thấy Chrome hoặc Edge để chụp màn hình"}

    tmp_dir = Path(tempfile.mkdtemp(prefix="phishguard_shot_"))
    shot_path = tmp_dir / "preview.png"
    profile_dir = tmp_dir / "profile"
    profile_dir.mkdir(exist_ok=True)
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--disable-extensions",
        "--disable-notifications",
        "--no-first-run",
        "--incognito",
        "--mute-audio",
        "--hide-scrollbars",
        f"--user-data-dir={profile_dir}",
        "--window-size=1280,1024",
        "--virtual-time-budget=5000",
        f"--screenshot={shot_path}",
        url,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
        if not shot_path.is_file() or shot_path.stat().st_size == 0:
            return {"available": False, "error": "Không tạo được ảnh chụp màn hình từ trang này"}
        encoded = base64.b64encode(shot_path.read_bytes()).decode("ascii")
        return {"available": True, "image": f"data:image/png;base64,{encoded}", "size": shot_path.stat().st_size}
    except subprocess.TimeoutExpired:
        return {"available": False, "error": "Quá thời gian chờ khi chụp màn hình trang web"}
    except Exception as exc:
        return {"available": False, "error": f"Lỗi chụp màn hình ({type(exc).__name__})"}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _domain_age_days(registered_at: str | None) -> int | None:
    if not registered_at:
        return None
    try:
        dt = datetime.fromisoformat(registered_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except Exception:
        return None


def compute_risk_assessment(url: str, ml_score: float, trusted: bool, info: dict, url_features: dict | None = None) -> dict:
    """Tổng hợp điểm thực tế (Tầng 2) từ điểm ML URL (Tầng 1) + HTML + SSL + RDAP + cấu trúc URL."""
    base_score = max(0.0, min(100.0, float(ml_score)))
    if trusted:
        return {
            "base_ml_score": round(base_score, 2),
            "final_score": 0.0,
            "level": "low",
            "summary": "Đánh giá cuối cùng: An toàn (Ít rủi ro) — tên miền nằm trong danh sách tổ chức uy tín đã xác minh.",
            "reasons": [
                {
                    "type": "safe",
                    "impact": "Danh sách trắng",
                    "text": "Tên miền thuộc danh sách uy tín (cơ quan nhà nước, giáo dục, ngân hàng hoặc báo chí lớn).",
                }
            ],
        }

    score = base_score
    reasons = [
        {
            "type": "danger" if base_score >= 75 else "warn" if base_score >= 50 else "safe",
            "impact": f"Gốc {base_score:.2f}%",
            "text": "Điểm trung bình ban đầu từ 5 mô hình học máy chỉ phân tích chuỗi URL (chưa đọc nội dung trang).",
        }
    ]

    # 1. Tín hiệu cấu trúc URL
    if url_features:
        if url_features.get("is_ip"):
            score += 15
            reasons.append({"type": "danger", "impact": "+15%", "text": "URL sử dụng địa chỉ IP trực tiếp thay vì tên miền."})
        if url_features.get("has_at"):
            score += 15
            reasons.append({"type": "danger", "impact": "+15%", "text": "URL chứa ký tự '@' — kỹ thuật che giấu tên miền đích."})
        if url_features.get("is_punycode"):
            score += 15
            reasons.append({"type": "danger", "impact": "+15%", "text": "Tên miền chứa mã Punycode ('xn--') — nghi ngờ giả mạo ký tự tương đồng."})
        if url_features.get("suspicious_tld"):
            score += 12
            reasons.append({"type": "danger", "impact": "+12%", "text": "Đuôi tên miền (TLD) nằm trong nhóm giá rẻ thường bị lạm dụng lừa đảo (.online, .xyz, .top...)."})
        if url_features.get("keyword_cnt", 0) > 0:
            score += 10
            reasons.append({"type": "danger", "impact": "+10%", "text": "URL chứa từ khóa nhạy cảm/thương hiệu (ngân hàng, đăng nhập, OTP, dịch vụ công...) nhưng không nằm trong danh sách trắng."})
        if url_features.get("is_vn_tld") and not url_features.get("keyword_cnt", 0) and not url_features.get("suspicious_tld"):
            score -= 8
            reasons.append({"type": "safe", "impact": "-8%", "text": "Sử dụng tên miền quốc gia '.vn' được quản lý định danh rõ ràng."})

    # 2. Tín hiệu nội dung HTML thực tế
    page = info.get("page") or {}
    cc = page.get("content_check")
    if cc:
        pw = cc.get("password_inputs", 0)
        forms = cc.get("forms_cnt", 0)
        terms = cc.get("sensitive_terms") or []
        high_risk_terms = [t for t in terms if t in ("otp", "mã xác thực", "số thẻ", "cvv", "cccd", "chứng minh nhân dân", "cmnd", "credit card", "bank account")]
        if pw > 0:
            score += 18
            reasons.append({"type": "danger", "impact": "+18%", "text": f"Phát hiện {pw} ô nhập mật khẩu trong trang — nguy cơ đánh cắp tài khoản nếu là tên miền lạ."})
        if high_risk_terms:
            score += 15
            reasons.append({"type": "danger", "impact": "+15%", "text": f"Nội dung trang nhắc tới thông tin cực nhạy cảm: {', '.join(high_risk_terms)}."})
        if pw == 0 and not high_risk_terms:
            if forms == 0 and not terms:
                score -= 38
                reasons.append({"type": "safe", "impact": "-38%", "text": f"Không có biểu mẫu đăng nhập, không có ô mật khẩu và không có từ khóa thu thập thông tin ({cc.get('img_cnt', 0)} hình ảnh, {cc.get('links_cnt', 0)} liên kết) — giống trang thông tin/sản phẩm bình thường."})
            elif forms == 0:
                score -= 22
                reasons.append({"type": "safe", "impact": "-22%", "text": "Không phát hiện form đăng nhập hay ô nhập mật khẩu trong mã HTML."})
            else:
                score -= 12
                reasons.append({"type": "warn", "impact": "-12%", "text": f"Có {forms} biểu mẫu thông thường nhưng không phát hiện ô nhập mật khẩu hay yêu cầu OTP/thẻ."})
    elif page.get("error"):
        reasons.append({"type": "warn", "impact": "0%", "text": f"Chưa đối chiếu được nội dung HTML ({page['error']})."})

    # 3. Trạng thái HTTP & chuyển hướng tên miền
    if page.get("status_code") == 200 and not page.get("redirected"):
        score -= 5
        reasons.append({"type": "safe", "impact": "-5%", "text": "Trang phản hồi ổn định (HTTP 200) và không chuyển hướng sang địa chỉ khác."})
    elif page.get("redirected") and page.get("final_url"):
        final_reg = extract_registrable_domain(urlsplit(page["final_url"]).hostname or "")
        orig_reg = info.get("registrable_domain") or ""
        if final_reg and orig_reg and final_reg != orig_reg:
            score += 12
            reasons.append({"type": "danger", "impact": "+12%", "text": f"Trang tự động chuyển hướng sang tên miền khác ({final_reg})."})

    # 4. Chứng chỉ SSL (HTTPS)
    ssl_info = info.get("ssl") or {}
    if ssl_info.get("valid"):
        score -= 8
        issuer = f" (cấp bởi {ssl_info['issuer']})" if ssl_info.get("issuer") else ""
        reasons.append({"type": "safe", "impact": "-8%", "text": f"Chứng chỉ SSL/HTTPS hợp lệ{issuer}."})
    else:
        score += 10
        reasons.append({"type": "danger", "impact": "+10%", "text": "Không có hoặc chứng chỉ SSL/HTTPS không hợp lệ."})

    # 5. Tuổi tên miền (RDAP/WHOIS)
    whois = info.get("whois") or {}
    age_days = _domain_age_days(whois.get("registered_at")) if whois.get("available") else None
    if age_days is not None:
        if age_days < 30:
            score += 10
            reasons.append({"type": "warn", "impact": "+10%", "text": f"Tên miền rất mới ({age_days} ngày tuổi) — nên kiểm chứng thêm trước khi giao dịch."})
        elif age_days < 90:
            score += 5
            reasons.append({"type": "warn", "impact": "+5%", "text": f"Tên miền còn khá mới ({age_days} ngày tuổi)."})
        elif age_days >= 365:
            score -= 12
            years = round(age_days / 365, 1)
            reasons.append({"type": "safe", "impact": "-12%", "text": f"Tên miền đã hoạt động lâu năm (khoảng {years} năm)."})

    final_score = round(max(0.0, min(100.0, score)), 2)
    level = "low" if final_score < 50 else "suspicious" if final_score < 75 else "high"
    if level == "low":
        summary = "Đánh giá cuối cùng: Ít rủi ro — sau khi đối chiếu nội dung HTML thực tế, SSL và thông tin tên miền, chưa thấy dấu hiệu thu thập thông tin lừa đảo."
    elif level == "suspicious":
        summary = "Đánh giá cuối cùng: Nghi vấn — có sự khác biệt giữa điểm URL và nội dung thực tế hoặc có yếu tố cần thận trọng (như tên miền mới). Hãy kiểm tra ảnh chụp màn hình trước khi thao tác."
    else:
        summary = "Đánh giá cuối cùng: Nguy cơ phishing cao — xuất hiện nhiều dấu hiệu rủi ro từ cấu trúc URL, nội dung trang hoặc hạ tầng tên miền. Không nên nhập thông tin cá nhân."

    return {
        "base_ml_score": round(base_score, 2),
        "final_score": final_score,
        "level": level,
        "summary": summary,
        "reasons": reasons,
    }
