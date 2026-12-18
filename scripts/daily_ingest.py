"""每日增量法說會收集與自動評分腳本（支援本機與 GitHub Actions Cron）。

安全與省錢設計：
1. 先查 DB call_exists(event_id)，已入庫標的絕不重打外部逐字稿 API 與 OpenAI。
2. 支援 --dry-run 演練、--symbols 指定標的、以及可選 --archive-dir 將原文壓縮冷備份（不進 DB）。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import load_env, load_universe
from core.adapters.providers import fetch_transcript
from core.db import call_exists, create_db_engine, init_db
from core.pipeline import IncomingCall, process_single_call


def _default_target_period() -> tuple[int, int]:
    """預設推算目前最新可能開完法說會之 (year, quarter)。"""
    now = datetime.now(timezone.utc)
    q = (now.month - 1) // 3 + 1
    return (now.year - 1, 4) if q == 1 else (now.year, q - 1)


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
    fetcher: Callable[..., Optional[IncomingCall]] = fetch_transcript,
    openai_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """執行增量法說會收集與端到端評分入庫，回傳統計摘要。"""
    load_env()
    prov = (provider or os.getenv("TRANSCRIPT_PROVIDER") or "").strip().lower()
    if not prov:
        raise RuntimeError("未指定逐字稿來源（請傳入 --provider 或於 .env 設定 TRANSCRIPT_PROVIDER）。")

    if year is None or quarter is None:
        def_yr, def_q = _default_target_period()
        year = year or def_yr
        quarter = quarter or def_q

    uni = load_universe()
    sector_map: Dict[str, str] = dict(uni.get("sector_map") or {})
    target_symbols = [s.strip().upper() for s in symbols] if symbols else list(uni["symbols"])

    engine = create_db_engine(database_url)
    init_db(engine)

    stats: Dict[str, Any] = {
        "provider": prov,
        "period": f"{year} Q{quarter}",
        "checked": 0,
        "skipped_existing": 0,
        "not_available": 0,
        "ingested": 0,
        "dry_run_found": 0,
        "errors": [],
    }

    for sym in target_symbols:
        stats["checked"] += 1
        eid = f"{sym}_{year}_Q{quarter}"

        # 先查 DB，已存在直接跳過，不耗逐字稿 API 與 OpenAI 額度
        if call_exists(engine, eid):
            stats["skipped_existing"] += 1
            continue

        try:
            incoming = fetcher(
                provider=prov,
                symbol=sym,
                year=year,
                quarter=quarter,
                gics_sector=sector_map.get(sym, ""),
            )
        except Exception as exc:
            stats["errors"].append({"event_id": eid, "stage": "fetch", "error": str(exc)})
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
                f"[Ingested] {res.event_id} | tier={res.call_score['tier']} | tokens={res.tokens_used}",
                flush=True,
            )
        except Exception as exc:
            stats["errors"].append({"event_id": eid, "stage": "pipeline", "error": str(exc)})

    print(f"[DailyIngest Summary] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="每日增量美股法說會收集與自動評分")
    p.add_argument("--provider", type=str, default=None, help="逐字稿來源：roic | alpha_vantage | api_ninjas")
    p.add_argument("--year", type=int, default=None, help="目標財報年份（預設自動推算最新一季）")
    p.add_argument("--quarter", type=int, default=None, choices=[1, 2, 3, 4], help="目標財報季度 1-4")
    p.add_argument("--symbols", nargs="+", default=None, help="選填，僅檢查指定股票代碼")
    p.add_argument("--database-url", type=str, default=None, help="選填，覆寫資料庫連線字串")
    p.add_argument("--dry-run", action="store_true", help="僅檢查可抓到哪些新場次，不呼叫 OpenAI 也不寫入 DB")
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
    )
