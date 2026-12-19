"""上雲前置準備測試：自動由舊到新回補佇列、--max-fetch 保護、財報日對齊與 SQLite->目標庫同步（零 API 費用）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from core.db import (
    count_table_rows,
    create_db_engine,
    get_plain_report,
    init_db,
    pack_vector_f16,
    save_plain_report,
    upsert_call_scores,
    upsert_embeddings,
)
from scripts.daily_ingest import (
    build_auto_catchup_queue,
    next_fiscal_period,
    resolve_real_call_date,
    run_daily_ingest,
)
from scripts.sync_sqlite_to_cloud import sync_sqlite_to_target
from tests.test_pipeline_e2e import _MockOpenAIClient, _sample_incoming_call, _seed_db_with_history


def test_auto_catchup_queue_orders_oldest_first_rolls_fiscal_year_and_skips_recent(tmp_path: Path) -> None:
    assert next_fiscal_period(2025, 3) == (2025, 4)
    assert next_fiscal_period(2025, 4) == (2026, 1)

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'q.db').as_posix()}")
    init_db(engine)
    base = {
        "source": "seed",
        "model_snapshot": "gpt-4o-mini-2024-07-18",
        "prompt_version": "v2",
        "prepared_optimism": 70.0,
        "qa_optimism": 64.0,
        "optimism_score": 67.0,
        "qa_tone_drop": -6.0,
        "ambiguity_score": 40.0,
        "qa_evasiveness": 35.0,
        "guidance_revision": 0.0,
        "tier": "NEUTRAL",
    }
    upsert_call_scores(
        engine,
        [
            # NVDA 最後一場較舊（2025-02-26, FY25 Q4）-> 排最前，下一季自動遞推為 2026 Q1
            {**base, "event_id": "NVDA_2025_Q4", "symbol": "NVDA", "year": 2025, "quarter": 4, "call_date": "2025-02-26"},
            # AAPL 最後一場次舊（2025-05-02, FY25 Q2）-> 排第二，下一季為 2025 Q3
            {**base, "event_id": "AAPL_2025_Q2", "symbol": "AAPL", "year": 2025, "quarter": 2, "call_date": "2025-05-02"},
            # MSFT 剛開過（2025-07-30，距 today=2025-09-01 僅 33 天 < 65 天）-> 應自動跳過省額度
            {**base, "event_id": "MSFT_2025_Q4", "symbol": "MSFT", "year": 2025, "quarter": 4, "call_date": "2025-07-30"},
        ],
    )

    q = build_auto_catchup_queue(
        engine,
        symbols=["AAPL", "MSFT", "NVDA"],
        sector_map={"AAPL": "IT", "MSFT": "IT", "NVDA": "IT"},
        today_iso="2025-09-01",
    )
    assert [t["symbol"] for t in q] == ["NVDA", "AAPL"]
    assert (q[0]["year"], q[0]["quarter"]) == (2026, 1)
    assert (q[1]["year"], q[1]["quarter"]) == (2025, 3)


def test_max_fetch_cap_and_real_date_fallback(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "cap.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    _seed_db_with_history(db_path)

    # 測試 yfinance 失敗時，resolve_real_call_date 回退 prev_call_date + 91 天（不擠在同一天）
    monkeypatch.setitem(sys.modules, "yfinance", None)
    approx = resolve_real_call_date("AAPL", prev_call_date="2025-05-02", today_iso="2025-10-01")
    assert approx == "2025-08-01"

    # 測試 --max-fetch 1 嚴格限制外部 API 呼叫次數
    fetched = []

    def _fake_fetcher(provider, symbol, year, quarter, call_date=None, **kw):
        fetched.append((symbol, year, quarter, call_date))
        return _sample_incoming_call(f"{symbol}_{year}_Q{quarter}", symbol, symbol, call_date or "2025-08-01")

    stats = run_daily_ingest(
        provider="alpha_vantage",
        symbols=["AAPL", "MKT00", "MKT01"],
        database_url=db_url,
        max_fetch=1,
        today_iso="2025-09-01",
        fetcher=_fake_fetcher,
        date_resolver=lambda sym, prev, today: "2025-05-22",
        openai_client=_MockOpenAIClient(),
    )
    assert stats["mode"] == "auto_catchup"
    assert stats["api_fetches"] == 1
    assert stats["stopped_by_max_fetch"] is True
    assert len(fetched) == 1


def test_sync_sqlite_to_target_copies_all_three_tables_idempotently(tmp_path: Path) -> None:
    src_path = tmp_path / "src.db"
    dst_path = tmp_path / "dst.db"

    src_engine = _seed_db_with_history(src_path)
    save_plain_report(
        src_engine,
        event_id="AAPL_2024_Q4",
        report={"headline": "測試同步快取"},
        prompt_version="narrator_v1",
        narrator_model="gpt-4o-mini-2024-07-18",
    )

    dst_url = f"sqlite:///{dst_path.as_posix()}"
    dst_counts_1 = sync_sqlite_to_target(source_sqlite_path=src_path, target_url=dst_url, batch_size=20)
    dst_counts_2 = sync_sqlite_to_target(source_sqlite_path=src_path, target_url=dst_url, batch_size=20)

    src_counts = count_table_rows(src_engine)
    assert dst_counts_1 == src_counts
    assert dst_counts_2 == src_counts  # 二次重跑完全冪等不重複

    dst_engine = create_db_engine(dst_url)
    rep = get_plain_report(dst_engine, "AAPL_2024_Q4")
    assert rep is not None and rep["report"]["headline"] == "測試同步快取"


def test_normalize_database_url_forces_psycopg2_driver() -> None:
    from config.settings import get_database_url

    assert get_database_url("postgresql://u:p@host:5432/postgres").startswith("postgresql+psycopg2://")
    assert get_database_url("postgres://u:p@host:5432/postgres").startswith("postgresql+psycopg2://")
    assert get_database_url("postgresql+psycopg://u:p@host/db").startswith("postgresql+psycopg://")
