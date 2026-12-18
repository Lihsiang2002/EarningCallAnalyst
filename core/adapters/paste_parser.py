"""任意純文字法說會逐字稿解析器 -> 標準 IncomingCall。

支援三種常見複製貼上格式：
1. 冒號前綴（Tim Cook - CEO: Good afternoon...）
2. 講者獨佔一行、發言接在下一行（Seeking Alpha / Stock Analysis 常見格式）
3. 無講者標記純段落（交由 clean.py 依 Q&A 提示語切分）
"""

from __future__ import annotations

import re
from typing import Dict, List

from config.settings import GUARDRAILS
from core.pipeline import IncomingCall


_COLON_SPEAKER_RX = re.compile(r"^([A-Z][A-Za-z0-9\.\-,\(\)\s]{1,55}):\s+(.+)$")
_STANDALONE_SPEAKER_RX = re.compile(
    r"^(?:Operator|[A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-zA-Z'\-]+){1,3}(?:\s*[-–—]\s*[A-Za-z0-9\s,&/\.]{2,40})?)$"
)


def parse_raw_text_to_segments(raw_text: str) -> List[Dict[str, str]]:
    """將自由格式逐字稿文字解析為標準 [{'speaker', 'text'}] 陣列。"""
    lines = [ln.strip() for ln in (raw_text or "").replace("\r\n", "\n").split("\n")]
    segments: List[Dict[str, str]] = []
    pending_speaker = ""

    for line in lines:
        if not line:
            continue

        m = _COLON_SPEAKER_RX.match(line)
        if m:
            pending_speaker = ""
            segments.append({"speaker": m.group(1).strip(), "text": m.group(2).strip()})
            continue

        # 單行講者名（無句尾標點、長度受限）：暫存等下一行合併為發言正文
        if len(line) <= 65 and not line.endswith((".", "?", "!", ",")) and _STANDALONE_SPEAKER_RX.match(line):
            pending_speaker = line
            continue

        if pending_speaker:
            segments.append({"speaker": pending_speaker, "text": line})
            pending_speaker = ""
        else:
            segments.append({"speaker": "", "text": line})

    return segments


def build_incoming_from_paste(
    raw_text: str,
    symbol: str,
    year: int,
    quarter: int,
    call_date: str,
    company_name: str = "",
    gics_sector: str = "",
    source: str = "manual_paste",
    enforce_length_guardrail: bool = True,
) -> IncomingCall:
    """驗證字數護欄並將貼上純文字封裝為標準 IncomingCall。"""
    text = (raw_text or "").strip()
    if enforce_length_guardrail:
        if len(text) < GUARDRAILS.min_paste_chars:
            raise ValueError(f"逐字稿字元數過短（{len(text)} < {GUARDRAILS.min_paste_chars}），請貼上完整內容。")
        if len(text) > GUARDRAILS.max_paste_chars:
            raise ValueError(f"逐字稿超過單次上限（{len(text)} > {GUARDRAILS.max_paste_chars} 字元）。")

    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("股票代碼 symbol 不可為空。")
    if quarter not in (1, 2, 3, 4):
        raise ValueError(f"quarter 必須為 1–4，收到：{quarter}")

    segments = parse_raw_text_to_segments(text)
    if not segments:
        raise ValueError("無法從輸入文字解析出任何有效段落。")

    return IncomingCall(
        event_id=f"{sym}_{int(year)}_Q{int(quarter)}",
        symbol=sym,
        year=int(year),
        quarter=int(quarter),
        call_date=str(call_date).strip()[:10],
        structured_content=segments,
        company_name=company_name.strip(),
        gics_sector=gics_sector.strip(),
        source=source,
    )
