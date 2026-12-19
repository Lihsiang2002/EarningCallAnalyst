"""每日增量法說會收集與自動回補腳本（支援本機與 GitHub Actions Cron）。

核心機制：
1. 自動遞推回補模式（未指定 --year/--quarter 時啟用）：
   - 依資料庫中每家公司「最新一季」按時間由舊到新排序，自動遞推下一財季 (Q4 -> year+1 Q1)。
   - 嚴格遵守 --max-fetch（預設 24，對應 Alpha Vantage 免費 25 次/天額度）且跳過 65 天內剛開過法說會的公司。
2. 真實法說會日期對齊：當 Alpha Vantage 未提供精確日期時，免費以 yfinance 查該場真實財報日
   （查不到時回退 prev_call_date + 91 天，避免 120 家擠在同一天破壞月曆）。
3. 冪等保護：先查 DB call_exists(event_id) 跳過已入庫場次，絕不浪費額度。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import desc, select

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import load_env, load_universe
from core.adapters.providers import fetch_transcript
from core.db import call_exists, call_scores_table, create_db_engine, init_db
from core.pipeline import IncomingCall, process_single_call


MIN_QUARTER_GAP_DAYS: int = 65


def next_fiscal_period(year: int, quarter: int) -> Tuple[int, int]:
    """依該公司最後一季自動遞推下一財季（自動相容財年領先 1 年的公司如 NVDA/CRM）。"""
    return (year + 1, 1) if quarter >= 4 else (year, quarter + 1)


def _get_latest_state_by_symbol(engine) -> Dict[str, Dict[str, Any]]:
    """讀取資料庫中每家公司的最新一筆 (call_date, year, quarter, company_name, gics_sector)。"""
    stmt = select(
        call_scores_table.c.symbol,
        call_scores_table.c.call_date,
        call_scores_table.c.year,
        call_scores_table.c.quarter,
        call_scores_table.c.company_name,
        call_scores_table.c.gics_sector,
    ).order_by(desc(call_scores_table.c.call_date), desc(call_scores_table.c.event_id))

    latest: Dict[str, Dict[str, Any]] = {}
    with engine.connect() as conn:
        for r in conn.execute(stmt).mappings():
            sym = str(r["symbol"])
            if sym not in latest:
                latest[sym] = dict(r)
    return latest


def build_auto_catchup_queue(
    engine,
    symbols: Sequence[str],
    sector_map: Dict[str, str],
    today_iso: Optional[str] = None,
    min_gap_days: int = MIN_QUARTER_GAP_DAYS,
) -> List[Dict[str, Any]]:
    """建立嚴格由舊到新排序的補齊佇列，跳過近期剛開完法說會的公司。"""
    today_dt = date.fromisoformat(today_iso) if today_iso else date.today()
    latest_map = _get_latest_state_by_symbol(engine)
    queue: List[Dict[str, Any]] = []

    for sym in symbols:
        st = latest_map.get(sym)
        if st is None:
            # 資料庫無歷史的新標的：先查前一季
            def_q = (today_dt.month - 1) // 3
            yr, qtr = (today_dt.year - 1, 4) if def_q == 0 else (today_dt.year, def_q)
            queue.append(
                {
                    "symbol": sym,
                    "year": yr,
                    "quarter": qtr,
                    "prev_call_date": None,
                    "company_name": "",
                    "gics_sector": sector_map.get(sym, ""),
                    "sort_date": "0000-01-01",
                }
            )
            continue

        prev_iso = str(st["call_date"])
        prev_dt = date.fromisoformat(prev_iso)
        if (today_dt - prev_dt).days < min_gap_days:
            continue  # 剛開過法說會，下一季尚不可能公布，省下免費 API 額度

        ny, nq = next_fiscal_period(int(st["year"]), int(st["quarter"]))
        queue.append(
            {
                "symbol": sym,
                "year": ny,
                "quarter": nq,
                "prev_call_date": prev_iso,
                "company_name": str(st.get("company_name") or ""),
                "gics_sector": str(st.get("gics_sector") or sector_map.get(sym, "")),
                "sort_date": prev_iso,
            }
        )

    # 嚴格依最後法說會日由舊到新排序，確保 2025 Q2 -> Q3 -> Q4 -> 2026 Q1 逐波前進不亂序
    queue.sort(key=lambda x: (x["sort_date"], x["symbol"]))
    return queue


def resolve_real_call_date(
    symbol: str,
    prev_call_date: Optional[str],
    today_iso: Optional[str] = None,
) -> str:
    """以免費 yfinance 查該標的在 prev_call_date 之後的第一個真實財報日；失敗則回退 +91 天。"""
    today_dt = date.fromisoformat(today_iso) if today_iso else date.today()
    min_dt = (date.fromisoformat(prev_call_date) + timedelta(days=45)) if prev_call_date else date(2016, 1, 1)

    try:
        import yfinance as yf

        ed = yf.Ticker(symbol).get_earnings_dates(limit=12)
        if ed is not None and not ed.empty:
            cand_dates = sorted({idx.date() for idx in ed.index if min_dt <= idx.date() <= today_dt})
            if cand_dates:
                return cand_dates[0].isoformat()
    except Exception:
        pass

    # shortcut: yfinance 偶發缺漏時以 prev_call_date + 91 天近似（保持各公司財報日自然錯開，不擠在同一天）
    if prev_call_date:
        approx = min(date.fromisoformat(prev_call_date) + timedelta(days=91), today_dt)
        return approx.isoformat()
    return today_dt.isoformat()


def _archive_raw_call(archive_dir: Path, call: IncomingCall) -> Path:
    """將單場逐字稿以 gzip 壓縮存為冷備份（約 15 KB/場，絕不進雲端資料庫）。"""
    archive_dir.mkdir(parents=True, exist_ok=True)
    out_path = archive_dir / f"{call.event_id}.json.gz"
    payload = {
        "event_id": call.event_id,
        "symbol": call.symbol,
        "company_name": call.company_name,
        "year": call.year,
        "quarter": call.quarter,
        "call_date": call.call_date,
        "source": call.source,
        "structured_content": list(call.structured_content),
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return out_path


def run_daily_ingest(
    provider: Optional[str] = None,
    year: Optional[int] = None,
    quarter: Optional[int] = None,
    symbols: Optional[Sequence[str]] = None,
    database_url: Optional[str] = None,
    dry_run: bool = False,
    archive_dir: Optional[Path] = None,
    max_fetch: Optional[int] = None,
    today_iso: Optional[str] = None,
    fetcher: Callable[..., Optional[IncomingCall]] = fetch_transcript,
    date_resolver: Callable[[str, Optional[str], Optional[str]], str] = resolve_real_call_date,
    openai_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """執行增量收集（支援指定單一財季或自動由舊到新遞推回補），回傳統計摘要。"""
    load_env()
    prov = (provider or os.getenv("TRANSCRIPT_PROVIDER") or "").strip().lower()
    if not prov:
        raise RuntimeError("未指定逐字稿來源（請傳入 --provider 或於 .env 設定 TRANSCRIPT_PROVIDER）。")

    uni = load_universe()
    sector_map: Dict[str, str] = dict(uni.get("sector_map") or {})
    target_symbols = [s.strip().upper() for s in symbols] if symbols else list(uni["symbols"])

    engine = create_db_engine(database_url)
    init_db(engine)

    # 若指定了 --year 與 --quarter，跑單季指定模式；否則自動建立由舊到新遞推佇列
    if year is not None and quarter is not None:
        latest_map = _get_latest_state_by_symbol(engine)
        tasks = [
            {
                "symbol": sym,
                "year": int(year),
                "quarter": int(quarter),
                "prev_call_date": (latest_map.get(sym) or {}).get("call_date"),
                "company_name": str((latest_map.get(sym) or {}).get("company_name") or ""),
                "gics_sector": sector_map.get(sym, ""),
            }
            for sym in target_symbols
        ]
        mode_label = f"explicit:{year}Q{quarter}"
    else:
        tasks = build_auto_catchup_queue(engine, target_symbols, sector_map, today_iso=today_iso)
        mode_label = "auto_catchup"

    stats: Dict[str, Any] = {
        "provider": prov,
        "mode": mode_label,
        "queue_size": len(tasks),
        "checked": 0,
        "api_fetches": 0,
        "skipped_existing": 0,
        "not_available": 0,
        "ingested": 0,
        "dry_run_found": 0,
        "stopped_by_max_fetch": False,
        "errors": [],
    }

    for task in tasks:
        if max_fetch is not None and stats["api_fetches"] >= max_fetch:
            stats["stopped_by_max_fetch"] = True
            break

        sym = task["symbol"]
        yr = int(task["year"])
        qtr = int(task["quarter"])
        eid = f"{sym}_{yr}_Q{qtr}"
        stats["checked"] += 1

        if call_exists(engine, eid):
            stats["skipped_existing"] += 1
            continue

        # 對 Alpha Vantage 先查真實財報日（僅在準備抓取時執行，避免白查）
        resolved_date = (
            date_resolver(sym, task.get("prev_call_date"), today_iso)
            if prov == "alpha_vantage"
            else None
        )

        stats["api_fetches"] += 1
        try:
            fetch_kw: Dict[str, Any] = {
                "provider": prov,
                "symbol": sym,
                "year": yr,
                "quarter": qtr,
                "company_name": task.get("company_name", ""),
                "gics_sector": task.get("gics_sector", ""),
            }
            if resolved_date:
                fetch_kw["call_date"] = resolved_date
            incoming = fetcher(**fetch_kw)
        except Exception as exc:
            err_msg = str(exc)
            stats["errors"].append({"event_id": eid, "stage": "fetch", "error": err_msg})
            # 若觸發日限額直接中止本輪，避免後面全數白打
            if "限流" in err_msg or "25 requests per day" in err_msg:
                break
            continue

        if incoming is None:
            stats["not_available"] += 1
            continue

        if dry_run:
            stats["dry_run_found"] += 1
            print(f"[DryRun] 發現待處理新場次：{incoming.event_id} ({incoming.call_date})", flush=True)
            continue

        if archive_dir is not None:
            _archive_raw_call(archive_dir, incoming)

        try:
            res = process_single_call(
                engine=engine,
                incoming=incoming,
                client=openai_client,
                persist=True,
                generate_report=True,
                fetch_extra_quotes=True,
            )
            stats["ingested"] += 1
            print(
                f"[Ingested] {res.event_id} ({incoming.call_date}) | tier={res.call_score['tier']} | tokens={res.tokens_used}",
                flush=True,
            )
        except Exception as exc:
            stats["errors"].append({"event_id": eid, "stage": "pipeline", "error": str(exc)})

    print(f"[DailyIngest Summary] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="每日增量美股法說會收集與自動回補")
    p.add_argument("--provider", type=str, default=None, help="逐字稿來源：alpha_vantage | api_ninjas | roic")
    p.add_argument("--year", type=int, default=None, help="選填，指定單一財年（留空則自動由舊到新遞推回補）")
    p.add_argument("--quarter", type=int, default=None, choices=[1, 2, 3, 4], help="選填，指定單一季度 1-4")
    p.add_argument("--symbols", nargs="+", default=None, help="選填，僅檢查指定股票代碼")
    p.add_argument("--max-fetch", type=int, default=24, help="單次最多呼叫外部逐字稿 API 次數（預設 24，對應免費日限額）")
    p.add_argument("--database-url", type=str, default=None, help="選填，覆寫資料庫連線字串")
    p.add_argument("--dry-run", action="store_true", help="僅檢查待抓場次，不呼叫 OpenAI 也不寫入 DB")
    p.add_argument("--archive-dir", type=Path, default=None, help="選填，將新原文壓縮備份為 .json.gz（不寫入 DB）")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_daily_ingest(
        provider=args.provider,
        year=args.year,
        quarter=args.quarter,
        symbols=args.symbols,
        database_url=args.database_url,
        dry_run=args.dry_run,
        archive_dir=args.archive_dir,
        max_fetch=args.max_fetch,
    )
