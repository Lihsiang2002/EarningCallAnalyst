"""一次性將本機 SQLite（radar.db）分批冪等同步至雲端資料庫（如 Supabase PostgreSQL）。

用途：
- 雲端環境沒有母專案的 ../data/，因此直接把本機已驗證之 4,415+ 場 call_scores、
  section_embeddings（float16 壓縮）與 plain_reports 快取整包推上 Supabase（約 40 MB）。
- 支援斷點重跑（冪等 upsert，同 event_id 覆蓋不重複）。

執行範例：
    cd earnings_radar
    ..\\.venv\\Scripts\\python.exe -m scripts.sync_sqlite_to_cloud --target-url "postgresql://..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from sqlalchemy import select

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import DEFAULT_SQLITE_PATH, load_env
from core.db import (
    call_scores_table,
    count_table_rows,
    create_db_engine,
    init_db,
    plain_reports_table,
    save_plain_report,
    section_embeddings_table,
    upsert_call_scores,
    upsert_embeddings,
)


def sync_sqlite_to_target(
    source_sqlite_path: Path = DEFAULT_SQLITE_PATH,
    target_url: Optional[str] = None,
    batch_size: int = 300,
) -> Dict[str, int]:
    """將本機 SQLite 三張核心資料表分批同步至目標資料庫並執行筆數檢核。"""
    t0 = time.perf_counter()
    load_env()

    if not source_sqlite_path.exists():
        raise FileNotFoundError(f"找不到本機來源 SQLite：{source_sqlite_path}")

    resolved_target = (target_url or os.getenv("DATABASE_URL") or "").strip()
    if not resolved_target:
        raise RuntimeError("請透過 --target-url 或環境變數 DATABASE_URL 指定目標雲端資料庫連線字串。")

    src_url = f"sqlite:///{source_sqlite_path.resolve().as_posix()}"
    if resolved_target == src_url:
        raise ValueError("來源與目標資料庫相同，中止同步。")

    src_engine = create_db_engine(src_url)
    dst_engine = create_db_engine(resolved_target)
    init_db(dst_engine)

    src_counts = count_table_rows(src_engine)
    print(f"[Sync] 來源 SQLite 筆數：{src_counts}", flush=True)

    # 1. 同步 call_scores
    with src_engine.connect() as conn:
        score_rows = [dict(r) for r in conn.execute(select(call_scores_table)).mappings().all()]
    n_scores = upsert_call_scores(dst_engine, score_rows, batch_size=batch_size)
    print(f"[Sync] 1/3 call_scores 已寫入：{n_scores:,} 筆", flush=True)

    # 2. 同步 section_embeddings（float16 二進位壓縮向量）
    with src_engine.connect() as conn:
        embed_rows = [dict(r) for r in conn.execute(select(section_embeddings_table)).mappings().all()]
    n_embeds = upsert_embeddings(dst_engine, embed_rows, batch_size=batch_size)
    print(f"[Sync] 2/3 section_embeddings 已寫入：{n_embeds:,} 筆", flush=True)

    # 3. 同步 plain_reports 快取
    with src_engine.connect() as conn:
        report_rows = [dict(r) for r in conn.execute(select(plain_reports_table)).mappings().all()]
    for r in report_rows:
        save_plain_report(
            dst_engine,
            event_id=str(r["event_id"]),
            report=json.loads(str(r["report_json"])),
            prompt_version=str(r["prompt_version"]),
            narrator_model=str(r["narrator_model"]),
        )
    print(f"[Sync] 3/3 plain_reports 已寫入：{len(report_rows):,} 筆", flush=True)

    dst_counts = count_table_rows(dst_engine)
    assert dst_counts["call_scores"] >= src_counts["call_scores"], f"同步筆數不足：{dst_counts}"
    assert dst_counts["section_embeddings"] >= src_counts["section_embeddings"], f"向量同步筆數不足：{dst_counts}"
    assert dst_counts["plain_reports"] >= src_counts["plain_reports"], f"報告快取同步筆數不足：{dst_counts}"

    elapsed = time.perf_counter() - t0
    print(f"[Sync 完成] 耗時 {elapsed:.1f}s | 目標資料庫筆數：{dst_counts}", flush=True)
    return dst_counts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="一次性將本機 SQLite 同步至雲端 Supabase PostgreSQL")
    p.add_argument("--source", type=Path, default=DEFAULT_SQLITE_PATH, help="本機 SQLite 路徑")
    p.add_argument("--target-url", type=str, default=None, help="目標雲端 DATABASE_URL（未填則讀環境變數）")
    p.add_argument("--batch-size", type=int, default=300, help="每批寫入筆數（預設 300）")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sync_sqlite_to_target(
        source_sqlite_path=args.source,
        target_url=args.target_url,
        batch_size=args.batch_size,
    )
