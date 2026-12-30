"""Official Korean statute fetcher (law.go.kr) and structured dataset loader."""

from __future__ import annotations

import http.cookiejar
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

OFFICIAL_LAWS: list[tuple[str, str, str]] = [
    ("ai_basic_act", "인공지능 발전과 신뢰 기반 조성 등에 관한 기본법", "인공지능발전과신뢰기반조성등에관한기본법"),
    ("pipa", "개인정보 보호법", "개인정보보호법"),
    ("efta", "전자금융거래법", "전자금융거래법"),
    ("icna", "정보통신망 이용촉진 및 정보보호 등에 관한 법률", "정보통신망이용촉진및정보보호등에관한법률"),
]

# Publicly disclosed KRX/DART FY2024 annual consolidated summary (KRW 100M / 억원, official DART business reports)
PUBLIC_DISCLOSURES: list[dict] = [
    {"corp_code": "005930", "corp_name": "삼성전자", "sector": "반도체·IT", "fiscal_year": 2024, "revenue_eok": 3008709, "operating_profit_eok": 327260, "rd_expense_eok": 349981, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "000660", "corp_name": "SK하이닉스", "sector": "반도체·AI메모리", "fiscal_year": 2024, "revenue_eok": 661930, "operating_profit_eok": 234673, "rd_expense_eok": 49544, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "035420", "corp_name": "NAVER", "sector": "플랫폼·AI", "fiscal_year": 2024, "revenue_eok": 107377, "operating_profit_eok": 19793, "rd_expense_eok": 18725, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "035720", "corp_name": "카카오", "sector": "플랫폼·AI", "fiscal_year": 2024, "revenue_eok": 78738, "operating_profit_eok": 4915, "rd_expense_eok": 12951, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "005380", "corp_name": "현대자동차", "sector": "모빌리티·AI", "fiscal_year": 2024, "revenue_eok": 1752312, "operating_profit_eok": 142396, "rd_expense_eok": 46210, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "373220", "corp_name": "LG에너지솔루션", "sector": "2차전지", "fiscal_year": 2024, "revenue_eok": 256196, "operating_profit_eok": 5754, "rd_expense_eok": 10882, "source": "DART 2024 사업보고서(연결)"},
    {"corp_code": "005930", "corp_name": "삼성전자", "sector": "반도체·IT", "fiscal_year": 2023, "revenue_eok": 2589355, "operating_profit_eok": 65670, "rd_expense_eok": 283528, "source": "DART 2023 사업보고서(연결)"},
    {"corp_code": "000660", "corp_name": "SK하이닉스", "sector": "반도체·AI메모리", "fiscal_year": 2023, "revenue_eok": 327657, "operating_profit_eok": -77303, "rd_expense_eok": 41884, "source": "DART 2023 사업보고서(연결)"},
    {"corp_code": "035420", "corp_name": "NAVER", "sector": "플랫폼·AI", "fiscal_year": 2023, "revenue_eok": 96706, "operating_profit_eok": 14888, "rd_expense_eok": 19926, "source": "DART 2023 사업보고서(연결)"},
    {"corp_code": "035720", "corp_name": "카카오", "sector": "플랫폼·AI", "fiscal_year": 2023, "revenue_eok": 75570, "operating_profit_eok": 4602, "rd_expense_eok": 12214, "source": "DART 2023 사업보고서(연결)"},
]


def fetch_official_laws(output_path: Path) -> list[dict]:
    """Fetch live statute articles from Korea Ministry of Government Legislation (law.go.kr)."""
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36")]

    all_articles: list[dict] = []
    for code, display_name, slug in OFFICIAL_LAWS:
        url = "https://www.law.go.kr/" + urllib.parse.quote("법령") + "/" + urllib.parse.quote(slug)
        html_page = opener.open(url, timeout=15).read().decode("utf-8", errors="ignore")
        m_seq = (
            re.search(r'id="lsiSeq"\s+value="(\d+)"', html_page)
            or re.search(r'name="lsiSeq"[^>]*value="(\d+)"', html_page)
            or re.search(r"lsiSeq['\"]?\s*[:=]\s*['\"]?(\d+)", html_page)
        )
        m_ef = re.search(r'id="efYd"\s+value="(\d+)"', html_page) or re.search(r"efYd\s*=\s*'(\d+)'", html_page)
        if not m_seq:
            continue
        seq = m_seq.group(1)
        ef = m_ef.group(1) if m_ef else ""
        post_data = urllib.parse.urlencode(
            {"lsiSeq": seq, "efYd": ef, "chrClsCd": "010202", "urlMode": "lsInfoR"}
        ).encode()
        req = urllib.request.Request(
            "https://www.law.go.kr/LSW/lsInfoR.do",
            data=post_data,
            headers={"Referer": url, "Content-Type": "application/x-www-form-urlencoded"},
        )
        body = opener.open(req, timeout=15).read().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(body, "html.parser")
        for div in soup.select("div.lawcon"):
            txt = re.sub(r"\s+", " ", div.get_text(" ", strip=True)).strip()
            m_art = re.match(r"(제\d+조(?:의\d+)?)\(([^)]+)\)", txt)
            if m_art and len(txt) > 30:
                all_articles.append(
                    {
                        "law_code": code,
                        "law_name": display_name,
                        "effective_date": ef,
                        "lsi_seq": seq,
                        "article_no": m_art.group(1),
                        "article_title": m_art.group(2),
                        "text": txt,
                        "source_url": url,
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_articles, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_articles


def load_laws(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
