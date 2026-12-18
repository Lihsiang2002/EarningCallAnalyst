"""瘦身版雙後端資料庫層（SQLAlchemy：本機 SQLite ⇄ 雲端 Supabase PostgreSQL）。

設計原則：
1. 不將完整逐字稿原文存入雲端資料庫，僅存結構化分數、PR 值、還原後關鍵原句、
   float16 語義向量與白話報告快取（4,412 場全量約 30–35 MB，遠低於 Supabase 500 MB 免費額度）。
2. 所有常用查詢與寫入皆封裝為語意清晰的 Python 函式，上層模組無須手寫原始 SQL。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import (
    Boolean,
    Column,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    and_,
    create_engine,
    delete,
    desc,
    func,
    select,
)

from config.settings import get_database_url


metadata = MetaData()

call_scores_table = Table(
    "call_scores",
    metadata,
    Column("event_id", String(64), primary_key=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("company_name", String(160), nullable=True),
    Column("gics_sector", String(80), nullable=True, index=True),
    Column("year", Integer, nullable=False),
    Column("quarter", Integer, nullable=False),
    Column("call_date", String(16), nullable=False, index=True),
    Column("word_count", Integer, nullable=True),
    Column("source", String(80), nullable=False),
    Column("model_snapshot", String(64), nullable=False),
    Column("prompt_version", String(32), nullable=False),
    # Stage 1A LLM 原始評分
    Column("prepared_optimism", Float, nullable=False),
    Column("qa_optimism", Float, nullable=False),
    Column("optimism_score", Float, nullable=False),
    Column("qa_tone_drop", Float, nullable=False),
    Column("ambiguity_score", Float, nullable=False),
    Column("qa_evasiveness", Float, nullable=False),
    Column("guidance_revision", Float, nullable=False),
    # 自身跨季基準差值（嚴格 Point-in-Time）
    Column("qoq_opt_diff", Float, nullable=True),
    Column("qoq_tone_drop_diff", Float, nullable=True),
    Column("opt_vs_trailing_4q_mean", Float, nullable=True),
    # Stage 1B Embedding 跨季語義偏移
    Column("prep_qa_divergence", Float, nullable=True),
    Column("qoq_prep_drift", Float, nullable=True),
    Column("qoq_qa_drift", Float, nullable=True),
    Column("yoy_prep_drift", Float, nullable=True),
    Column("prep_drift_vs_4q_centroid", Float, nullable=True),
    Column("qa_drift_vs_4q_centroid", Float, nullable=True),
    # 嚴格因果過去 240 場分位 PR 值（0–100）與燈號
    Column("pr_opt_vs_4q", Float, nullable=True),
    Column("pr_ambiguity", Float, nullable=True),
    Column("pr_evasiveness", Float, nullable=True),
    Column("pr_prep_drift_4q", Float, nullable=True),
    Column("pr_qoq_prep_drift", Float, nullable=True),
    Column("pr_window_n", Integer, nullable=False, default=0),
    Column("tier", String(32), nullable=False, index=True),
    Column("tier_flags_json", Text, nullable=False, default="[]"),
    Column("is_cold_start", Boolean, nullable=False, default=False),
    # 關鍵證據原句（保留 anon 與還原後 raw）與摘要
    Column("optimistic_quote_anon", Text, nullable=True),
    Column("optimistic_quote_raw", Text, nullable=True),
    Column("optimistic_quote_aligned", Boolean, nullable=False, default=False),
    Column("evasive_quote_anon", Text, nullable=True),
    Column("evasive_quote_raw", Text, nullable=True),
    Column("evasive_quote_aligned", Boolean, nullable=False, default=False),
    Column("extra_quotes_json", Text, nullable=True),
    Column("brief_rationale", Text, nullable=True),
    Column("created_at", String(40), nullable=False),
)

Index("ix_call_scores_symbol_date", call_scores_table.c.symbol, call_scores_table.c.call_date)

section_embeddings_table = Table(
    "section_embeddings",
    metadata,
    Column("event_id", String(64), ForeignKey("call_scores.event_id", ondelete="CASCADE"), primary_key=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("call_date", String(16), nullable=False, index=True),
    Column("embed_model", String(64), nullable=False),
    Column("dim", Integer, nullable=False),
    Column("prep_vec_f16", LargeBinary, nullable=True),
    Column("qa_vec_f16", LargeBinary, nullable=True),
)

Index("ix_section_embed_symbol_date", section_embeddings_table.c.symbol, section_embeddings_table.c.call_date)

plain_reports_table = Table(
    "plain_reports",
    metadata,
    Column("event_id", String(64), ForeignKey("call_scores.event_id", ondelete="CASCADE"), primary_key=True),
    Column("prompt_version", String(32), nullable=False),
    Column("narrator_model", String(64), nullable=False),
    Column("report_json", Text, nullable=False),
    Column("generated_at", String(40), nullable=False),
)

usage_limits_table = Table(
    "usage_limits",
    metadata,
    Column("client_hash", String(64), primary_key=True),
    Column("usage_date", String(16), primary_key=True),
    Column("paste_count", Integer, nullable=False, default=0),
    Column("updated_at", String(40), nullable=False),
)


# ==================== 向量 float16 壓縮／還原工具 ====================
def pack_vector_f16(vec: Optional[Sequence[float] | np.ndarray]) -> Optional[bytes]:
    """將單位向量以 float16 小端序壓縮為 bytes（1536 維僅佔 3 KB，餘弦距離誤差 < 1e-3）。"""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype("<f2").tobytes()


def unpack_vector_f16(blob: Optional[bytes], expected_dim: Optional[int] = None) -> Optional[np.ndarray]:
    """將 float16 bytes 還原為 L2 正規化 float32 向量。"""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype="<f2").astype(np.float32)
    if expected_dim is not None and arr.size != expected_dim:
        raise ValueError(f"向量維度不符：預期 {expected_dim}，實際 {arr.size}")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return (arr / norm).astype(np.float32)


# ==================== 連線與建表 ====================
def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """建立 SQLAlchemy Engine（支援本機 SQLite 與雲端 PostgreSQL）。"""
    url = get_database_url(database_url)
    kwargs: Dict[str, Any] = {"future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_pre_ping"] = True
    return create_engine(url, **kwargs)


def init_db(engine: Engine) -> None:
    """冪等建立所有資料表與索引（不覆寫既有資料）。"""
    metadata.create_all(engine)


def _clean_row_for_db(row: Dict[str, Any], valid_cols: Sequence[str]) -> Dict[str, Any]:
    """統一補齊所有表內欄位（缺失值填 None）並將 NaN 轉為 None，確保 SQLAlchemy 批次寫入鍵值完全對齊。"""
    cleaned: Dict[str, Any] = {}
    for k in valid_cols:
        if k not in row:
            cleaned[k] = None
            continue
        v = row[k]
        if isinstance(v, float) and np.isnan(v):
            cleaned[k] = None
        elif isinstance(v, (np.floating,)):
            fv = float(v)
            cleaned[k] = None if np.isnan(fv) else fv
        elif isinstance(v, (np.integer,)):
            cleaned[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            cleaned[k] = bool(v)
        else:
            cleaned[k] = v
    return cleaned


# ==================== 高階 Python 資料存取函式 ====================
def upsert_call_scores(engine: Engine, rows: Iterable[Dict[str, Any]], batch_size: int = 500) -> int:
    """批次冪等寫入（覆蓋同 event_id）call_scores，回傳寫入筆數。"""
    valid_cols = [c.name for c in call_scores_table.columns]
    prepared = [_clean_row_for_db(r, valid_cols) for r in rows]
    if not prepared:
        return 0

    now_iso = datetime.now(timezone.utc).isoformat()
    for r in prepared:
        if r.get("created_at") is None:
            r["created_at"] = now_iso
        if r.get("tier_flags_json") is None:
            r["tier_flags_json"] = "[]"
        if r.get("is_cold_start") is None:
            r["is_cold_start"] = False
        if r.get("optimistic_quote_aligned") is None:
            r["optimistic_quote_aligned"] = False
        if r.get("evasive_quote_aligned") is None:
            r["evasive_quote_aligned"] = False
        if r.get("pr_window_n") is None:
            r["pr_window_n"] = 0

    with engine.begin() as conn:
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            ids = [r["event_id"] for r in chunk]
            conn.execute(delete(call_scores_table).where(call_scores_table.c.event_id.in_(ids)))
            conn.execute(call_scores_table.insert(), chunk)
    return len(prepared)


def upsert_embeddings(engine: Engine, rows: Iterable[Dict[str, Any]], batch_size: int = 500) -> int:
    """批次冪等寫入 section_embeddings，回傳寫入筆數。"""
    valid_cols = [c.name for c in section_embeddings_table.columns]
    prepared = [_clean_row_for_db(r, valid_cols) for r in rows]
    if not prepared:
        return 0

    with engine.begin() as conn:
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            ids = [r["event_id"] for r in chunk]
            conn.execute(
                delete(section_embeddings_table).where(section_embeddings_table.c.event_id.in_(ids))
            )
            conn.execute(section_embeddings_table.insert(), chunk)
    return len(prepared)


def get_call_by_id(engine: Engine, event_id: str) -> Optional[Dict[str, Any]]:
    """依主鍵 event_id 查詢單場法說會評分紀錄。"""
    stmt = select(call_scores_table).where(call_scores_table.c.event_id == event_id)
    with engine.connect() as conn:
        row = conn.execute(stmt).mappings().first()
    return dict(row) if row else None


def call_exists(engine: Engine, event_id: str) -> bool:
    """檢查指定 event_id 是否已入庫（供排程冪等防重複扣費）。"""
    stmt = select(call_scores_table.c.event_id).where(call_scores_table.c.event_id == event_id)
    with engine.connect() as conn:
        return conn.execute(stmt).first() is not None


def get_latest_calls(
    engine: Engine,
    limit: int = 100,
    tier: Optional[str] = None,
    symbol: Optional[str] = None,
    sector: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """查詢最新法說會清單（依 call_date 倒序），供每日雷達首頁篩選。"""
    conditions = []
    if tier:
        conditions.append(call_scores_table.c.tier == tier)
    if symbol:
        conditions.append(call_scores_table.c.symbol == symbol.strip().upper())
    if sector:
        conditions.append(call_scores_table.c.gics_sector == sector)

    stmt = select(call_scores_table)
    if conditions:
        stmt = stmt.where(and_(*conditions))
    stmt = stmt.order_by(desc(call_scores_table.c.call_date), call_scores_table.c.event_id).limit(limit)

    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings().all()]


def get_company_history(
    engine: Engine,
    symbol: str,
    before_date: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """查詢單一公司之歷史法說會（回傳按時間由舊到新排序，供近 4 季基線與趨勢圖使用）。"""
    sym = symbol.strip().upper()
    conditions = [call_scores_table.c.symbol == sym]
    if before_date:
        conditions.append(call_scores_table.c.call_date < before_date)

    stmt = (
        select(call_scores_table)
        .where(and_(*conditions))
        .order_by(desc(call_scores_table.c.call_date), desc(call_scores_table.c.event_id))
        .limit(limit)
    )
    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(stmt).mappings().all()]
    rows.reverse()
    return rows


def get_company_embeddings(
    engine: Engine,
    symbol: str,
    before_date: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """查詢單一公司歷史區段向量（按時間由舊到新排序，並自動還原為 float32 單位向量）。"""
    sym = symbol.strip().upper()
    conditions = [section_embeddings_table.c.symbol == sym]
    if before_date:
        conditions.append(section_embeddings_table.c.call_date < before_date)

    stmt = (
        select(section_embeddings_table)
        .where(and_(*conditions))
        .order_by(
            desc(section_embeddings_table.c.call_date),
            desc(section_embeddings_table.c.event_id),
        )
        .limit(limit)
    )
    with engine.connect() as conn:
        raw_rows = [dict(r) for r in conn.execute(stmt).mappings().all()]
    raw_rows.reverse()

    out: List[Dict[str, Any]] = []
    for r in raw_rows:
        dim = int(r["dim"])
        out.append(
            {
                "event_id": r["event_id"],
                "symbol": r["symbol"],
                "call_date": r["call_date"],
                "embed_model": r["embed_model"],
                "prep_vec": unpack_vector_f16(r["prep_vec_f16"], expected_dim=dim),
                "qa_vec": unpack_vector_f16(r["qa_vec_f16"], expected_dim=dim),
            }
        )
    return out


def get_causal_window_scores(
    engine: Engine,
    before_date: str,
    limit: int = 240,
) -> List[Dict[str, Any]]:
    """查詢嚴格早於 before_date 之最近 N 場全市場法說會分數（零未來洩漏）。"""
    cols = (
        call_scores_table.c.event_id,
        call_scores_table.c.call_date,
        call_scores_table.c.opt_vs_trailing_4q_mean,
        call_scores_table.c.ambiguity_score,
        call_scores_table.c.qa_evasiveness,
        call_scores_table.c.prep_drift_vs_4q_centroid,
        call_scores_table.c.qoq_prep_drift,
    )
    stmt = (
        select(*cols)
        .where(call_scores_table.c.call_date < before_date)
        .order_by(desc(call_scores_table.c.call_date), desc(call_scores_table.c.event_id))
        .limit(limit)
    )
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings().all()]


def get_plain_report(engine: Engine, event_id: str) -> Optional[Dict[str, Any]]:
    """讀取 Stage 2 白話報告永久快取；不存在則回傳 None。"""
    stmt = select(plain_reports_table).where(plain_reports_table.c.event_id == event_id)
    with engine.connect() as conn:
        row = conn.execute(stmt).mappings().first()
    if not row:
        return None
    result = dict(row)
    result["report"] = json.loads(result["report_json"])
    return result


def save_plain_report(
    engine: Engine,
    event_id: str,
    report: Dict[str, Any],
    prompt_version: str,
    narrator_model: str,
) -> None:
    """冪等寫入 Stage 2 白話報告快取。"""
    payload = {
        "event_id": event_id,
        "prompt_version": prompt_version,
        "narrator_model": narrator_model,
        "report_json": json.dumps(report, ensure_ascii=False),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with engine.begin() as conn:
        conn.execute(delete(plain_reports_table).where(plain_reports_table.c.event_id == event_id))
        conn.execute(plain_reports_table.insert(), payload)


def check_and_increment_usage(
    engine: Engine,
    client_hash: str,
    usage_date: str,
    client_limit: int,
    site_limit: int,
) -> Tuple[bool, str, int, int]:
    """檢查並累加當日貼上分析次數，回傳 (是否允許, 說明訊息, 個人已用次數, 全站已用次數)。"""
    now_iso = datetime.now(timezone.utc).isoformat()
    with engine.begin() as conn:
        site_total = int(
            conn.execute(
                select(func.coalesce(func.sum(usage_limits_table.c.paste_count), 0)).where(
                    usage_limits_table.c.usage_date == usage_date
                )
            ).scalar_one()
        )
        client_row = conn.execute(
            select(usage_limits_table.c.paste_count).where(
                and_(
                    usage_limits_table.c.client_hash == client_hash,
                    usage_limits_table.c.usage_date == usage_date,
                )
            )
        ).first()
        client_used = int(client_row[0]) if client_row else 0

        if site_total >= site_limit:
            return (
                False,
                f"今日全站免費試用額度（{site_limit} 場）已達上限，請明日再試或輸入自己的 OpenAI Key。",
                client_used,
                site_total,
            )
        if client_used >= client_limit:
            return (
                False,
                f"您今日免費試用額度（{client_limit} 場）已用完，請明日再試或輸入自己的 OpenAI Key。",
                client_used,
                site_total,
            )

        new_client = client_used + 1
        if client_row:
            conn.execute(
                usage_limits_table.update()
                .where(
                    and_(
                        usage_limits_table.c.client_hash == client_hash,
                        usage_limits_table.c.usage_date == usage_date,
                    )
                )
                .values(paste_count=new_client, updated_at=now_iso)
            )
        else:
            conn.execute(
                usage_limits_table.insert().values(
                    client_hash=client_hash,
                    usage_date=usage_date,
                    paste_count=new_client,
                    updated_at=now_iso,
                )
            )
        return True, "OK", new_client, site_total + 1


def count_table_rows(engine: Engine) -> Dict[str, int]:
    """回傳各核心資料表筆數統計（供遷移與健康檢查使用）。"""
    with engine.connect() as conn:
        return {
            "call_scores": int(conn.execute(select(func.count()).select_from(call_scores_table)).scalar_one()),
            "section_embeddings": int(
                conn.execute(select(func.count()).select_from(section_embeddings_table)).scalar_one()
            ),
            "plain_reports": int(
                conn.execute(select(func.count()).select_from(plain_reports_table)).scalar_one()
            ),
        }
