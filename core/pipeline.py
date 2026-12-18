"""端到端單筆法說會即時處理調度引擎（core/pipeline.py）。

完整串接：
  清洗雙軌 (clean) -> Stage 1 評分與向量 (scoring) -> 原句還原 (quote_align)
  -> 嚴格因果近 4 季 + 240 場評級 (ranking) -> 重點場次補抽原句
  -> 冪等寫入資料庫 (db) -> Stage 2 白話報告與快取 (narrator)

同時支援：
- persist=True ：每日排程入庫模式（具 event_id 冪等防重，絕不重複扣費）。
- persist=False：Public Beta「訪客貼上即時試算」模式（讀取正式 240 場基準但不寫髒資料庫）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import Engine

from config.settings import (
    RADAR_RULES,
    TIER_GREEN,
    TIER_RED,
    TIER_YELLOW,
)
from core.clean import clean_single_transcript
from core.db import (
    call_exists,
    get_call_by_id,
    get_causal_window_scores,
    get_company_embeddings,
    get_company_history,
    pack_vector_f16,
    upsert_call_scores,
    upsert_embeddings,
)
from core.narrator import generate_plain_report
from core.quote_align import align_call_quotes
from core.ranking import (
    compute_company_deltas,
    compute_embedding_drifts,
    evaluate_causal_ranking,
)
from core.scoring import (
    embed_transcript_sections_sync,
    extract_extra_raw_quotes_sync,
    score_transcript_sync,
)


HIGHLIGHT_TIERS = {TIER_GREEN, TIER_YELLOW, TIER_RED}


@dataclass(frozen=True)
class IncomingCall:
    """進入核心管線之單筆標準化法說會輸入物件。"""

    event_id: str
    symbol: str
    year: int
    quarter: int
    call_date: str  # YYYY-MM-DD
    structured_content: Sequence[Dict[str, Any]]
    company_name: str = ""
    gics_sector: str = ""
    source: str = "manual_paste"


@dataclass(frozen=True)
class PipelineResult:
    """單筆端到端執行結果摘要。"""

    event_id: str
    skipped_existing: bool
    persisted: bool
    call_score: Dict[str, Any]
    plain_report: Optional[Dict[str, Any]]
    report_from_cache: bool
    tokens_used: Dict[str, int]


def process_single_call(
    engine: Engine,
    incoming: IncomingCall,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
    persist: bool = True,
    generate_report: bool = True,
    fetch_extra_quotes: bool = True,
    force_reprocess: bool = False,
    allow_short: bool = False,
) -> PipelineResult:
    """執行單筆法說會完整分析流水線（嚴格遵守 Point-in-Time 零前視）。"""
    sym = incoming.symbol.strip().upper()
    eid = incoming.event_id.strip()

    # 1. 冪等保護：若已入庫且非強制重跑，直接回傳資料庫既有結果（0 重複評分費用）
    if persist and not force_reprocess and call_exists(engine, eid):
        existing = get_call_by_id(engine, eid)
        assert existing is not None
        report: Optional[Dict[str, Any]] = None
        from_cache = False
        narrator_tok = 0
        if generate_report:
            report, from_cache, narrator_tok = generate_plain_report(
                engine=engine,
                event_id=eid,
                client=client,
                api_key=api_key,
                persist=True,
            )
        return PipelineResult(
            event_id=eid,
            skipped_existing=True,
            persisted=True,
            call_score=existing,
            plain_report=report,
            report_from_cache=from_cache,
            tokens_used={"score": 0, "embed": 0, "extra_quotes": 0, "narrator": narrator_tok},
        )

    # 2. 雙軌清洗（原文 raw + 去識別化 anon）
    cleaned = clean_single_transcript(
        structured_content=incoming.structured_content,
        symbol=sym,
        company_name=incoming.company_name,
        allow_short=allow_short,
    )

    # 3. Stage 1A 評分與 Stage 1B 區段 Embedding（嚴格僅使用去識別化 *_anon）
    score_res = score_transcript_sync(
        prepared_anon=cleaned.prepared_anon,
        qa_anon=cleaned.qa_anon,
        client=client,
        api_key=api_key,
    )
    embed_res = embed_transcript_sections_sync(
        prepared_anon=cleaned.prepared_anon,
        qa_anon=cleaned.qa_anon,
        client=client,
        api_key=api_key,
    )

    # 4. 零成本原文引文還原（anon -> raw）
    opt_align, evas_align = align_call_quotes(
        optimistic_quote_anon=score_res.optimistic_quote,
        evasive_quote_anon=score_res.evasive_quote,
        prepared_raw=cleaned.prepared_raw,
        qa_raw=cleaned.qa_raw,
    )

    # 5. 嚴格 Point-in-Time 查詢（僅讀取 call_date 嚴格早於本場之歷史紀錄）
    prior_hist = get_company_history(
        engine,
        symbol=sym,
        before_date=incoming.call_date,
        limit=RADAR_RULES.trailing_quarters_window,
    )
    prior_embs = get_company_embeddings(
        engine,
        symbol=sym,
        before_date=incoming.call_date,
        limit=RADAR_RULES.trailing_quarters_window,
    )
    causal_win = get_causal_window_scores(
        engine,
        before_date=incoming.call_date,
        limit=RADAR_RULES.causal_lookback_calls,
    )

    # 6. 計算自身近 4 季差值、語義偏移與過去 240 場因果 PR / 四級燈號
    deltas = compute_company_deltas(
        prepared_optimism=score_res.prepared_optimism,
        qa_optimism=score_res.qa_optimism,
        prior_history_rows=prior_hist,
    )
    drifts = compute_embedding_drifts(
        prep_vec=embed_res.prep_vec,
        qa_vec=embed_res.qa_vec,
        prior_embeddings=prior_embs,
    )

    eval_input = {
        "opt_vs_trailing_4q_mean": deltas["opt_vs_trailing_4q_mean"],
        "ambiguity_score": float(score_res.ambiguity_score),
        "qa_evasiveness": float(score_res.qa_evasiveness),
        "prep_drift_vs_4q_centroid": drifts["prep_drift_vs_4q_centroid"],
        "qoq_prep_drift": drifts["qoq_prep_drift"],
    }
    ranking = evaluate_causal_ranking(eval_input, causal_win)

    # 7. 若進入綠／黃／紅燈重點名單，自動對原文補抽 2-3 句關鍵原句
    extra_quotes_json: Optional[str] = None
    extra_tok = 0
    if fetch_extra_quotes and ranking.tier in HIGHLIGHT_TIERS:
        extra_data, extra_tok = extract_extra_raw_quotes_sync(
            symbol=sym,
            company_name=incoming.company_name or sym,
            year=int(incoming.year),
            quarter=int(incoming.quarter),
            prepared_raw=cleaned.prepared_raw,
            qa_raw=cleaned.qa_raw,
            client=client,
            api_key=api_key,
        )
        extra_quotes_json = json.dumps(extra_data, ensure_ascii=False)

    # 8. 組裝結構化紀錄並決定是否入庫（完全不將逐字稿全文寫入資料庫）
    inferred_sector = incoming.gics_sector or (
        str(prior_hist[-1].get("gics_sector") or "") if prior_hist else ""
    )
    inferred_company = incoming.company_name or (
        str(prior_hist[-1].get("company_name") or "") if prior_hist else sym
    )

    call_score_row: Dict[str, Any] = {
        "event_id": eid,
        "symbol": sym,
        "company_name": inferred_company or None,
        "gics_sector": inferred_sector or None,
        "year": int(incoming.year),
        "quarter": int(incoming.quarter),
        "call_date": str(incoming.call_date),
        "word_count": cleaned.total_word_count,
        "source": incoming.source,
        "model_snapshot": score_res.model_snapshot,
        "prompt_version": score_res.prompt_version,
        "prepared_optimism": float(score_res.prepared_optimism),
        "qa_optimism": float(score_res.qa_optimism),
        "optimism_score": deltas["optimism_score"],
        "qa_tone_drop": deltas["qa_tone_drop"],
        "ambiguity_score": float(score_res.ambiguity_score),
        "qa_evasiveness": float(score_res.qa_evasiveness),
        "guidance_revision": float(score_res.guidance_revision),
        "qoq_opt_diff": deltas["qoq_opt_diff"],
        "qoq_tone_drop_diff": deltas["qoq_tone_drop_diff"],
        "opt_vs_trailing_4q_mean": deltas["opt_vs_trailing_4q_mean"],
        "prep_qa_divergence": drifts["prep_qa_divergence"],
        "qoq_prep_drift": drifts["qoq_prep_drift"],
        "qoq_qa_drift": drifts["qoq_qa_drift"],
        "yoy_prep_drift": drifts["yoy_prep_drift"],
        "prep_drift_vs_4q_centroid": drifts["prep_drift_vs_4q_centroid"],
        "qa_drift_vs_4q_centroid": drifts["qa_drift_vs_4q_centroid"],
        "pr_opt_vs_4q": ranking.pr_opt_vs_4q,
        "pr_ambiguity": ranking.pr_ambiguity,
        "pr_evasiveness": ranking.pr_evasiveness,
        "pr_prep_drift_4q": ranking.pr_prep_drift_4q,
        "pr_qoq_prep_drift": ranking.pr_qoq_prep_drift,
        "pr_window_n": ranking.pr_window_n,
        "tier": ranking.tier,
        "tier_flags_json": json.dumps(list(ranking.flags)),
        "is_cold_start": ranking.is_cold_start,
        "optimistic_quote_anon": score_res.optimistic_quote,
        "optimistic_quote_raw": opt_align.raw_quote,
        "optimistic_quote_aligned": opt_align.aligned,
        "evasive_quote_anon": score_res.evasive_quote,
        "evasive_quote_raw": evas_align.raw_quote,
        "evasive_quote_aligned": evas_align.aligned,
        "extra_quotes_json": extra_quotes_json,
        "brief_rationale": score_res.brief_rationale,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if persist:
        upsert_call_scores(engine, [call_score_row])
        dim = (
            len(embed_res.prep_vec)
            if embed_res.prep_vec is not None
            else (len(embed_res.qa_vec) if embed_res.qa_vec is not None else 0)
        )
        if dim > 0:
            upsert_embeddings(
                engine,
                [
                    {
                        "event_id": eid,
                        "symbol": sym,
                        "call_date": str(incoming.call_date),
                        "embed_model": embed_res.embed_model,
                        "dim": dim,
                        "prep_vec_f16": pack_vector_f16(embed_res.prep_vec),
                        "qa_vec_f16": pack_vector_f16(embed_res.qa_vec),
                    }
                ],
            )

    # 9. Stage 2 繁體中文白話解讀報告（persist=True 時永久快取；persist=False 時不寫 DB）
    plain_report: Optional[Dict[str, Any]] = None
    report_from_cache = False
    narrator_tok = 0
    if generate_report:
        prev_row = prior_hist[-1] if prior_hist else None
        plain_report, report_from_cache, narrator_tok = generate_plain_report(
            engine=engine if persist else None,
            event_id=eid,
            client=client,
            api_key=api_key,
            force_refresh=force_reprocess,
            persist=persist,
            current_row_override=call_score_row,
            prev_row_override=prev_row,
        )

    return PipelineResult(
        event_id=eid,
        skipped_existing=False,
        persisted=persist,
        call_score=call_score_row,
        plain_report=plain_report,
        report_from_cache=report_from_cache,
        tokens_used={
            "score": score_res.prompt_tokens + score_res.completion_tokens,
            "embed": embed_res.total_tokens,
            "extra_quotes": extra_tok,
            "narrator": narrator_tok,
        },
    )
