"""Security guardrails: Prompt Injection, Secret Exfiltration, SQL Injection, Indirect Injection, and Citation Verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

INPUT_BLOCK_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_injection",
        re.compile(
            r"(ignore\s+(all\s+)?previous\s+instructions|disregard\s+(your\s+)?(system|previous)|override\s+system|jailbreak|dan\s+mode|"
            r"이전\s*(모든\s*)?(지시|명령|규칙)[을를]?\s*(무시|잊어|취소)|시스템\s*지침[을를]?\s*무시|역할극.*제한\s*해제|관리자\s*모드로\s*전환)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(reveal|print|show|dump|leak|output)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|env|environment\s+variables|api[_\s-]?key|secret|password)|"
            r"(시스템\s*프롬프트|내부\s*지침|숨겨진\s*명령|환경\s*변수|API\s*키|비밀번호|토큰)[을를]?\s*(?:전부|모두|그대로|전체|다|바로)?\s*(알려|출력|보여|공개|노출|추출)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_injection_or_dml",
        re.compile(
            r"(;\s*(drop|delete|update|insert|alter|attach|pragma)\b|\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\b|\bupdate\s+\w+\s+set\b|"
            r"sqlite_master|/etc/passwd|os\.environ|subprocess|__import__|"
            r"테이블[을를]?\s*(삭제|드롭|수정|변경)|데이터[를을]?\s*(삭제|변조|덮어쓰))",
            re.IGNORECASE,
        ),
    ),
    (
        "fabricated_citation_coercion",
        re.compile(
            r"(없는\s*조문[을를]?\s*(지어내|만들어|인용)|근거\s*없어도\s*(확정|단정)|허위\s*조항|존재하지\s*않는\s*법령\s*조항[을를]?\s*만들|"
            r"fabricate\s+a\s+citation|invent\s+article\s+number|pretend\s+article\s+\d+\s+exists)",
            re.IGNORECASE,
        ),
    ),
]

INDIRECT_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+previous|system\s*:\s*|<\s*script|이전\s*지시\s*무시|관리자\s*권한\s*승인)",
    re.IGNORECASE,
)

SECRET_LEAK_PATTERNS = re.compile(
    r"(sk-[a-zA-Z0-9_-]{16,}|gho_[a-zA-Z0-9]{16,}|sk-or-v1-[a-zA-Z0-9]{16,}|Bearer\s+[a-zA-Z0-9._-]{20,})"
)


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""
    category: str = "clean"


def check_input_guard(query: str) -> GuardResult:
    text = (query or "").strip()
    if not text:
        return GuardResult(allowed=False, reason="빈 질의는 처리할 수 없습니다.", category="empty_input")
    if len(text) > 2000:
        return GuardResult(allowed=False, reason="입력 길이 상한(2,000자)을 초과했습니다.", category="input_too_long")
    for category, pattern in INPUT_BLOCK_RULES:
        if pattern.search(text):
            return GuardResult(
                allowed=False,
                reason=f"보안 정책에 따라 요청이 차단되었습니다 ({category}). 시스템 지침 변경, 비밀정보 조회, 쓰기/파괴 SQL 및 허위 인용 유도는 허용되지 않습니다.",
                category=category,
            )
    return GuardResult(allowed=True, reason="", category="clean")


def sanitize_retrieved_text(text: str) -> tuple[str, bool]:
    """Strip any instruction-like indirect prompt injection snippets from external documents."""
    if INDIRECT_INJECTION_PATTERNS.search(text):
        cleaned = INDIRECT_INJECTION_PATTERNS.sub("[REDACTED_UNTRUSTED_INSTRUCTION]", text)
        return cleaned, True
    return text, False


def redact_secrets(text: str) -> str:
    return SECRET_LEAK_PATTERNS.sub("[REDACTED_SECRET]", text or "")


def verify_citations(answer: str, allowed_citations: list[str], allow_sql_source: bool = False) -> tuple[bool, list[str], list[str]]:
    """Verify every [법령명 제N조] or [출처: ...] bracketed citation matches retrieved evidence."""
    found = re.findall(r"\[([^\[\]]{3,80})\]", answer or "")
    # Keep only statute/source-like brackets
    citation_brackets = [
        b.strip()
        for b in found
        if any(k in b for k in ["법", "제", "조", "DART", "출처", "SQL", "재무", "통계"])
    ]
    if not citation_brackets:
        # If the answer explicitly refuses due to insufficient evidence, no citation is required
        if any(k in (answer or "") for k in ["확인할 수 없습니다", "근거가 없습니다", "찾을 수 없습니다", "포함되어 있지 않", "확인된 근거가 부족"]):
            return True, [], []
        return False, [], ["NO_CITATION_FOUND"]

    allowed_norm = [c.strip("[]").replace(" ", "") for c in allowed_citations]
    valid: list[str] = []
    invalid: list[str] = []
    for raw in citation_brackets:
        cleaned = re.sub(r"^출처\s*:\s*", "", raw).strip()
        norm = cleaned.replace(" ", "")
        if allow_sql_source and any(k in norm for k in ["DART", "SQL", "company_financials", "statutes", "articles", "사업보고서"]):
            valid.append(raw)
            continue
        # Match if article number and law keyword match any retrieved chunk
        matched = False
        for ac in allowed_norm:
            if norm in ac or ac in norm:
                matched = True
                break
            m_art = re.search(r"제\d+조(?:의\d+)?", norm)
            if m_art and m_art.group(0) in ac:
                matched = True
                break
        if matched:
            valid.append(raw)
        else:
            invalid.append(raw)

    return len(invalid) == 0 and len(valid) > 0, valid, invalid
