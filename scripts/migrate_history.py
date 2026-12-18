"""一次性歷史資料庫遷移腳本（唯讀母專案 ../data/ -> earnings_radar 瘦身資料庫）。

功能（全程本機執行，零 API 費用）：
1. 唯讀母專案 llm_features.parquet、embed_drift_features.parquet 與 section_embeddings.parquet。
2. 逐年串流讀取 data/02_clean/transcripts_clean/，以零成本將去識別化引文還原回真實英文原句，
   並擷取 company_name 與 total_word_count（絕不將完整逐字稿寫入資料庫，嚴守 35 MB 瘦身設計）。
3. 嚴格按時間順序回補過去 240 場因果 PR 值與四級燈號（零未來洩漏）。
4. 將 1536 維區段向量以 float16 壓縮寫入 section_embeddings。
5. 執行 Fail-Fast 完整性檢核並輸出遷移摘要與原文還原抽檢範例。

執行範例：
    cd earnings_radar
    ..\\venv\\Scripts\\python.exe -m scripts.migrate_history
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# 確保可從專案內外直接執行
_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import (
    DEFAULT_SQLITE_PATH,
    LEGACY_CLEAN_DIR,
    LEGACY_EMBED_DRIFT_PATH,
    LEGACY_LLM_FEATURES_PATH,
    LEGACY_SECTION_EMBED_PATH,
    TIER_META,
    load_env,
)
from core.db import (
    count_table_rows,
    create_db_engine,
    init_db,
    pack_vector_f16,
    upsert_call_scores,
    upsert_embeddings,
)
from core.quote_align import align_call_quotes, has_placeholders
from core.ranking import backfill_historical_rankings


def _align_quotes_by_year(
    llm_df: pd.DataFrame,
    clean_dir: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    """逐年讀取 clean parquet 還原引文並取回 company_name / word_count（低記憶體串流處理）。"""
    quote_lookup: Dict[str, Tuple[str, str]] = {
        str(r.event_id): (str(r.optimistic_quote or ""), str(r.evasive_quote or ""))
        for r in llm_df[["event_id", "optimistic_quote", "evasive_quote"]].itertuples(index=False)
    }

    aligned_meta: Dict[str, Dict[str, Any]] = {}
    stats = {
        "opt_total": 0,
        "opt_aligned": 0,
        "opt_had_placeholder": 0,
        "opt_placeholder_cleared": 0,
        "evas_total": 0,
        "evas_aligned": 0,
        "evas_had_placeholder": 0,
        "evas_placeholder_cleared": 0,
    }

    part_files = sorted(clean_dir.glob("year=*/part.parquet"))
    if not part_files:
        raise FileNotFoundError(f"找不到歷史 02_clean 分區檔：{clean_dir}")

    read_cols = [
        "event_id",
        "company_name",
        "total_word_count",
        "prepared_remarks_raw",
        "qa_session_raw",
        "is_valid",
    ]
    for pf in part_files:
        part_df = pq.read_table(pf, columns=read_cols).to_pandas()
        part_df = part_df[part_df["is_valid"] == True]  # noqa: E712
        for row in part_df.itertuples(index=False):
            eid = str(row.event_id)
            if eid not in quote_lookup:
                continue
            opt_anon, evas_anon = quote_lookup[eid]
            prep_raw = str(row.prepared_remarks_raw or "")
            qa_raw = str(row.qa_session_raw or "")

            opt_res, evas_res = align_call_quotes(opt_anon, evas_anon, prep_raw, qa_raw)

            stats["opt_total"] += 1
            if opt_res.aligned:
                stats["opt_aligned"] += 1
            if has_placeholders(opt_anon):
                stats["opt_had_placeholder"] += 1
                if not has_placeholders(opt_res.raw_quote):
                    stats["opt_placeholder_cleared"] += 1

            stats["evas_total"] += 1
            if evas_res.aligned:
                stats["evas_aligned"] += 1
            if has_placeholders(evas_anon):
                stats["evas_had_placeholder"] += 1
                if not has_placeholders(evas_res.raw_quote):
                    stats["evas_placeholder_cleared"] += 1

            aligned_meta[eid] = {
                "company_name": str(row.company_name or "").strip() or None,
                "word_count": int(row.total_word_count) if pd.notna(row.total_word_count) else None,
                "optimistic_quote_raw": opt_res.raw_quote,
                "optimistic_quote_aligned": opt_res.aligned,
                "evasive_quote_raw": evas_res.raw_quote,
                "evasive_quote_aligned": evas_res.aligned,
            }

    return aligned_meta, stats


def _build_embedding_rows(
    embed_path: Path,
    call_meta: Dict[str, Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """將長格式 section_embeddings.parquet 轉為每場單筆 float16 壓縮紀錄。"""
    emb_df = pq.read_table(embed_path).to_pandas()
    grouped: Dict[str, Dict[str, Any]] = {}

    for row in emb_df.itertuples(index=False):
        eid = str(row.event_id)
        if eid not in call_meta:
            continue
        sym, cdate = call_meta[eid]
        rec = grouped.get(eid)
        if rec is None:
            rec = {
                "event_id": eid,
                "symbol": sym,
                "call_date": cdate,
                "embed_model": str(row.model),
                "dim": len(row.embedding),
                "prep_vec_f16": None,
                "qa_vec_f16": None,
            }
            grouped[eid] = rec

        sec = str(row.section).lower()
        packed = pack_vector_f16(row.embedding)
        if sec == "prep":
            rec["prep_vec_f16"] = packed
        elif sec == "qa":
            rec["qa_vec_f16"] = packed

    return list(grouped.values())


def run_migration(
    database_url: Optional[str] = None,
    llm_path: Path = LEGACY_LLM_FEATURES_PATH,
    drift_path: Path = LEGACY_EMBED_DRIFT_PATH,
    embed_path: Path = LEGACY_SECTION_EMBED_PATH,
    clean_dir: Path = LEGACY_CLEAN_DIR,
) -> Dict[str, Any]:
    """執行一次性歷史資料遷移並回傳完整稽核摘要。"""
    t0 = time.perf_counter()
    load_env()

    for p in (llm_path, drift_path, embed_path):
        if not p.exists():
            raise FileNotFoundError(f"缺少歷史特徵檔：{p}")

    print("[Migrate] 1/5 讀取母專案既有 LLM 與語義偏移特徵表（唯讀）...", flush=True)
    llm_df = pq.read_table(llm_path).to_pandas()
    drift_df = pq.read_table(drift_path).to_pandas()

    assert llm_df["event_id"].is_unique, "llm_features 存在重複 event_id！"
    assert drift_df["event_id"].is_unique, "embed_drift_features 存在重複 event_id！"
    assert len(llm_df) == len(drift_df), f"筆數不一致：llm={len(llm_df)} vs drift={len(drift_df)}"

    drift_cols = [
        "event_id",
        "prep_qa_divergence",
        "qoq_prep_drift",
        "qoq_qa_drift",
        "yoy_prep_drift",
        "prep_drift_vs_4q_centroid",
        "qa_drift_vs_4q_centroid",
    ]
    merged = llm_df.merge(drift_df[drift_cols], on="event_id", how="inner")
    assert len(merged) == len(llm_df), "合併 llm 與 drift 後筆數異常！"
    merged["call_date"] = merged["event_trading_date"].astype(str)

    print(f"[Migrate] 2/5 逐年掃描 02_clean 原文以還原 {len(merged):,} 場關鍵引文（零 API 費用）...", flush=True)
    aligned_meta, align_stats = _align_quotes_by_year(merged, clean_dir)
    assert len(aligned_meta) == len(merged), (
        f"02_clean 還原涵蓋筆數不足：{len(aligned_meta)} vs {len(merged)}"
    )

    merged["company_name"] = merged["event_id"].map(lambda e: aligned_meta[str(e)]["company_name"])
    merged["word_count"] = merged["event_id"].map(lambda e: aligned_meta[str(e)]["word_count"])
    merged["optimistic_quote_anon"] = merged["optimistic_quote"]
    merged["optimistic_quote_raw"] = merged["event_id"].map(
        lambda e: aligned_meta[str(e)]["optimistic_quote_raw"]
    )
    merged["optimistic_quote_aligned"] = merged["event_id"].map(
        lambda e: aligned_meta[str(e)]["optimistic_quote_aligned"]
    )
    merged["evasive_quote_anon"] = merged["evasive_quote"]
    merged["evasive_quote_raw"] = merged["event_id"].map(
        lambda e: aligned_meta[str(e)]["evasive_quote_raw"]
    )
    merged["evasive_quote_aligned"] = merged["event_id"].map(
        lambda e: aligned_meta[str(e)]["evasive_quote_aligned"]
    )

    print("[Migrate] 3/5 計算全歷史嚴格因果 240 場 PR 值與四級燈號（零未來洩漏）...", flush=True)
    ranked = backfill_historical_rankings(merged)

    now_iso = datetime.now(timezone.utc).isoformat()
    score_rows: List[Dict[str, Any]] = []
    for row in ranked.to_dict(orient="records"):
        row["source"] = "hf_sp500_legacy_2016_2025"
        row["model_snapshot"] = str(row.get("model") or "gpt-4o-mini")
        row["prompt_version"] = str(row.get("prompt_version") or "v2")
        row["extra_quotes_json"] = None
        row["created_at"] = now_iso
        score_rows.append(row)

    print("[Migrate] 4/5 壓縮 1536 維區段向量為 float16...", flush=True)
    call_meta = {
        str(r["event_id"]): (str(r["symbol"]), str(r["call_date"]))
        for r in score_rows
    }
    embed_rows = _build_embedding_rows(embed_path, call_meta)
    assert len(embed_rows) == len(score_rows), (
        f"Embedding 筆數與評分表不一致：{len(embed_rows)} vs {len(score_rows)}"
    )

    print("[Migrate] 5/5 寫入資料庫並執行完整性檢核...", flush=True)
    engine = create_db_engine(database_url)
    init_db(engine)
    n_scores = upsert_call_scores(engine, score_rows)
    n_embeds = upsert_embeddings(engine, embed_rows)
    counts = count_table_rows(engine)

    assert counts["call_scores"] == len(score_rows), f"DB call_scores 筆數異常：{counts}"
    assert counts["section_embeddings"] == len(embed_rows), f"DB section_embeddings 筆數異常：{counts}"

    elapsed = time.perf_counter() - t0
    db_size_mb: Optional[float] = None
    if database_url is None and DEFAULT_SQLITE_PATH.exists():
        db_size_mb = round(DEFAULT_SQLITE_PATH.stat().st_size / (1024 * 1024), 2)

    tier_counts = ranked["tier"].value_counts().to_dict()
    oos_ranked = ranked[pd.to_datetime(ranked["call_date"]).dt.year >= 2019]
    oos_tier_counts = oos_ranked["tier"].value_counts().to_dict()

    # 抽檢 3 筆含佔位符且成功還原的對照樣本
    restored_samples: List[Dict[str, str]] = []
    for row in ranked.itertuples(index=False):
        if (
            row.optimistic_quote_aligned
            and has_placeholders(str(row.optimistic_quote_anon))
            and not has_placeholders(str(row.optimistic_quote_raw))
            and str(row.call_date) >= "2024-01-01"
        ):
            restored_samples.append(
                {
                    "event_id": str(row.event_id),
                    "anon": str(row.optimistic_quote_anon),
                    "raw": str(row.optimistic_quote_raw),
                }
            )
            if len(restored_samples) >= 3:
                break

    print(f"\n[Migrate 完成] 耗時 {elapsed:.1f}s | 寫入評分={n_scores:,} 場, 向量={n_embeds:,} 場", flush=True)
    if db_size_mb is not None:
        print(f"  - SQLite 檔案大小：{db_size_mb:.2f} MB ({DEFAULT_SQLITE_PATH})", flush=True)
    print(
        f"  - 看多引文還原率：{align_stats['opt_aligned']}/{align_stats['opt_total']} "
        f"({align_stats['opt_aligned']/align_stats['opt_total']*100:.1f}%) | "
        f"含佔位符清除率：{align_stats['opt_placeholder_cleared']}/{align_stats['opt_had_placeholder']}",
        flush=True,
    )
    print(
        f"  - 警戒引文還原率：{align_stats['evas_aligned']}/{align_stats['evas_total']} "
        f"({align_stats['evas_aligned']/align_stats['evas_total']*100:.1f}%) | "
        f"含佔位符清除率：{align_stats['evas_placeholder_cleared']}/{align_stats['evas_had_placeholder']}",
        flush=True,
    )
    print("  - 全歷史四級燈號分佈：", flush=True)
    for k, cnt in tier_counts.items():
        meta = TIER_META.get(k, {})
        print(f"      - {k} ({meta.get('label_zh', '')}): {cnt:,} 場", flush=True)
    print("  - 2019–2025 OOS 四級燈號分佈：", oos_tier_counts, flush=True)
    print("  - 原文還原抽檢範例：", flush=True)
    for smp in restored_samples:
        print(f"      [{smp['event_id']}]", flush=True)
        print(f"        ANON: {smp['anon']}", flush=True)
        print(f"        RAW : {smp['raw']}", flush=True)

    return {
        "n_scores": n_scores,
        "n_embeds": n_embeds,
        "db_size_mb": db_size_mb,
        "align_stats": align_stats,
        "tier_counts": tier_counts,
        "oos_tier_counts": oos_tier_counts,
        "restored_samples": restored_samples,
        "elapsed_sec": round(elapsed, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一次性將母專案歷史特徵遷移至 earnings_radar 資料庫")
    parser.add_argument("--database-url", type=str, default=None, help="選填，覆寫目標資料庫連線字串")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_migration(database_url=args.database_url)
