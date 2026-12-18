"""美股逐字稿 API 轉接層（Alpha Vantage / API Ninjas / ROIC.ai）。

設計原則：統一輸出 IncomingCall，重用 core.scoring.call_with_retry，無多餘抽象。
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import requests

from core.adapters.paste_parser import parse_raw_text_to_segments
from core.pipeline import IncomingCall
from core.scoring import call_with_retry


HTTP_TIMEOUT_SEC: float = 30.0
_LAST_AV_CALL_TS: float = 0.0
AV_MIN_INTERVAL_SEC: float = 1.5


def _normalize_date(raw_date: Any, fallback_year: int, fallback_quarter: int) -> str:
    """將常見 ISO / YYYY-MM-DD / Unix 時間戳轉為 YYYY-MM-DD；缺失則回退季末估算日。"""
    if isinstance(raw_date, (int, float)) and raw_date > 1_000_000_000:
        return datetime.fromtimestamp(float(raw_date), tz=timezone.utc).strftime("%Y-%m-%d")
    s = str(raw_date or "").strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    # shortcut: API 未附 call_date 時以財季後一個月 15 日近似，接上正式財報日曆後應改讀精確交易日
    month_map = {1: "04-15", 2: "07-15", 3: "10-15", 4: "01-15"}
    yr = fallback_year + 1 if fallback_quarter == 4 else fallback_year
    return f"{yr}-{month_map.get(fallback_quarter, '01-15')}"


def _get_json(url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    """帶指數退避重試之 HTTP GET JSON；404 回傳 None，其餘異常直接拋出。"""
    def _req():
        resp = requests.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT_SEC)
        if resp.status_code == 404:
            return None
        if resp.status_code in (401, 403):
            raise PermissionError(f"逐字稿 API 驗證失敗（HTTP {resp.status_code}），請檢查 TRANSCRIPT_API_KEY。")
        resp.raise_for_status()
        return resp.json()

    return call_with_retry(_req)


def fetch_alpha_vantage(
    symbol: str,
    year: int,
    quarter: int,
    api_key: str,
    company_name: str = "",
    gics_sector: str = "",
    call_date: Optional[str] = None,
) -> Optional[IncomingCall]:
    """抓取 Alpha Vantage EARNINGS_CALL_TRANSCRIPT（原生帶 speaker/content 陣列，內建 1.5s 節流防觸發 1 req/s 限制）。"""
    global _LAST_AV_CALL_TS
    wait = AV_MIN_INTERVAL_SEC - (time.monotonic() - _LAST_AV_CALL_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_AV_CALL_TS = time.monotonic()

    sym = symbol.strip().upper()
    data = _get_json(
        "https://www.alphavantage.co/query",
        params={
            "function": "EARNINGS_CALL_TRANSCRIPT",
            "symbol": sym,
            "quarter": f"{year}Q{quarter}",
            "apikey": api_key,
        },
    )
    if not isinstance(data, dict):
        return None
    if data.get("Note") or data.get("Information"):
        raise RuntimeError(f"Alpha Vantage 限流或額度不足：{data.get('Note') or data.get('Information')}")
    raw_items = data.get("transcript") or []
    if not raw_items:
        return None

    segments: List[Dict[str, str]] = [
        {"speaker": str(it.get("speaker") or "").strip(), "text": str(it.get("content") or "").strip()}
        for it in raw_items
        if isinstance(it, dict) and (it.get("speaker") or it.get("content"))
    ]
    if not segments:
        return None

    return IncomingCall(
        event_id=f"{sym}_{year}_Q{quarter}",
        symbol=sym,
        year=year,
        quarter=quarter,
        call_date=call_date or _normalize_date(data.get("date"), year, quarter),
        structured_content=segments,
        company_name=company_name,
        gics_sector=gics_sector,
        source="alpha_vantage",
    )


def fetch_api_ninjas(
    symbol: str,
    year: int,
    quarter: int,
    api_key: str,
    company_name: str = "",
    gics_sector: str = "",
) -> Optional[IncomingCall]:
    """抓取 API Ninjas /v1/earningstranscript（支援 transcript_split 結構陣列或全文回退）。"""
    sym = symbol.strip().upper()
    data = _get_json(
        "https://api.api-ninjas.com/v1/earningstranscript",
        params={"ticker": sym, "year": year, "quarter": quarter},
        headers={"X-Api-Key": api_key},
    )
    if not isinstance(data, dict) or not (data.get("transcript_split") or data.get("transcript")):
        return None

    split_items = data.get("transcript_split")
    if isinstance(split_items, list) and split_items:
        segments = [
            {
                "speaker": str(it.get("speaker") or "").strip(),
                "text": str(it.get("text") or "").strip(),
            }
            for it in split_items
            if isinstance(it, dict) and (it.get("speaker") or it.get("text"))
        ]
    else:
        segments = parse_raw_text_to_segments(str(data.get("transcript") or ""))

    if not segments:
        return None

    return IncomingCall(
        event_id=f"{sym}_{year}_Q{quarter}",
        symbol=sym,
        year=year,
        quarter=quarter,
        call_date=_normalize_date(data.get("date"), year, quarter),
        structured_content=segments,
        company_name=company_name,
        gics_sector=gics_sector,
        source="api_ninjas",
    )


def fetch_roic(
    symbol: str,
    year: int,
    quarter: int,
    api_key: str,
    company_name: str = "",
    gics_sector: str = "",
) -> Optional[IncomingCall]:
    """抓取 ROIC.ai 法說會逐字稿（shortcut: 若 ROIC 更新 endpoint 路徑，僅需調整此 URL）。"""
    sym = symbol.strip().upper()
    data = _get_json(
        f"https://api.roic.ai/v2/tickers/{sym}/earnings-calls/transcripts",
        params={"year": year, "quarter": quarter, "apikey": api_key},
    )
    if not data:
        return None
    item = data[0] if isinstance(data, list) else data
    if not isinstance(item, dict):
        return None

    raw_segs = item.get("segments") or item.get("transcript_split")
    if isinstance(raw_segs, list) and raw_segs:
        segments = [
            {
                "speaker": str(it.get("speaker") or "").strip(),
                "text": str(it.get("text") or it.get("content") or "").strip(),
            }
            for it in raw_segs
            if isinstance(it, dict) and (it.get("speaker") or it.get("text") or it.get("content"))
        ]
    else:
        segments = parse_raw_text_to_segments(str(item.get("content") or item.get("transcript") or ""))

    if not segments:
        return None

    return IncomingCall(
        event_id=f"{sym}_{year}_Q{quarter}",
        symbol=sym,
        year=year,
        quarter=quarter,
        call_date=_normalize_date(item.get("date") or item.get("call_date"), year, quarter),
        structured_content=segments,
        company_name=company_name,
        gics_sector=gics_sector,
        source="roic",
    )


PROVIDERS: Dict[str, Callable[..., Optional[IncomingCall]]] = {
    "alpha_vantage": fetch_alpha_vantage,
    "api_ninjas": fetch_api_ninjas,
    "roic": fetch_roic,
}


def fetch_transcript(
    provider: str,
    symbol: str,
    year: int,
    quarter: int,
    api_key: Optional[str] = None,
    company_name: str = "",
    gics_sector: str = "",
    call_date: Optional[str] = None,
) -> Optional[IncomingCall]:
    """依 provider 名稱派發抓取單場逐字稿；未查到場次時回傳 None。"""
    key_name = (provider or "").strip().lower()
    if key_name not in PROVIDERS:
        raise ValueError(f"不支援的逐字稿來源：{provider!r}，可用：{sorted(PROVIDERS)}")
    resolved_key = (api_key or os.getenv("TRANSCRIPT_API_KEY") or "").strip()
    if not resolved_key:
        raise RuntimeError("未設定 TRANSCRIPT_API_KEY，請於 .env 或 GitHub Secrets 填入。")
    extra = {"call_date": call_date} if (call_date and key_name == "alpha_vantage") else {}
    return PROVIDERS[key_name](
        symbol=symbol,
        year=year,
        quarter=quarter,
        api_key=resolved_key,
        company_name=company_name,
        gics_sector=gics_sector,
        **extra,
    )
