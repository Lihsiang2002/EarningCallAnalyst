"""嚴格 Point-in-Time 自身基線、語義偏移、240 場因果分位與四級燈號評級引擎。

所有公式皆與母專案驗證版本（04_llm_extract.py / 05_embed_drift.py / Stage 6）保持一致：
1. 自身基線（opt_vs_trailing_4q_mean）僅使用該公司嚴格早於本場之過去 2–4 季分數。
2. 全市場分位 PR 與門檻判定僅使用嚴格早於本場 call_date 之最近 240 場全市場事件（零未來洩漏）。
3. 燈號判定直接採用與 OOS 實證一致之分位臨界值，避免離散整數同分導致門檻偏移。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    RADAR_RULES,
    TIER_COLD_START,
    TIER_GREEN,
    TIER_NEUTRAL,
    TIER_RED,
    TIER_YELLOW,
)


@dataclass(frozen=True)
class RankingEvaluation:
    """單場法說會之因果 PR 值與四級燈號評估結果。"""

    pr_opt_vs_4q: Optional[float]
    pr_ambiguity: Optional[float]
    pr_evasiveness: Optional[float]
    pr_prep_drift_4q: Optional[float]
    pr_qoq_prep_drift: Optional[float]
    pr_window_n: int
    tier: str
    flags: Tuple[str, ...]
    is_cold_start: bool


def _is_finite(v: Any) -> bool:
    if v is None:
        return False
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def _valid_float_array(values: Sequence[Any]) -> np.ndarray:
    arr = np.array([float(v) for v in values if _is_finite(v)], dtype=np.float64)
    return arr


def cosine_distance(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> Optional[float]:
    """計算兩單位向量間餘弦距離（1 - cos_sim）；任一缺失則回傳 None。"""
    if v1 is None or v2 is None:
        return None
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    sim = float(np.dot(a / na, b / nb))
    sim = max(-1.0, min(1.0, sim))
    return round(1.0 - sim, 6)


def compute_centroid(vectors: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """計算多個單位向量之等權質心並 L2 正規化。"""
    valid = [np.asarray(v, dtype=np.float64) for v in vectors if v is not None]
    if not valid:
        return None
    mean_vec = np.mean(np.stack(valid, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm <= 1e-12:
        return None
    return (mean_vec / norm).astype(np.float32)


def compute_company_deltas(
    prepared_optimism: float,
    qa_optimism: float,
    prior_history_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """依嚴格早於本場的同公司歷史（由舊到新排序）計算基礎複合分與跨季差值。"""
    optimism_score = round((float(prepared_optimism) + float(qa_optimism)) / 2.0, 4)
    qa_tone_drop = round(float(qa_optimism) - float(prepared_optimism), 4)

    qoq_opt_diff: Optional[float] = None
    qoq_tone_drop_diff: Optional[float] = None
    opt_vs_trailing_4q_mean: Optional[float] = None

    if prior_history_rows:
        prev = prior_history_rows[-1]
        if _is_finite(prev.get("optimism_score")):
            qoq_opt_diff = round(optimism_score - float(prev["optimism_score"]), 4)
        if _is_finite(prev.get("qa_tone_drop")):
            qoq_tone_drop_diff = round(qa_tone_drop - float(prev["qa_tone_drop"]), 4)

    trailing = prior_history_rows[-RADAR_RULES.trailing_quarters_window :]
    trailing_opts = [float(r["optimism_score"]) for r in trailing if _is_finite(r.get("optimism_score"))]
    if len(trailing_opts) >= RADAR_RULES.trailing_quarters_min:
        opt_vs_trailing_4q_mean = round(optimism_score - float(np.mean(trailing_opts)), 4)

    return {
        "optimism_score": optimism_score,
        "qa_tone_drop": qa_tone_drop,
        "qoq_opt_diff": qoq_opt_diff,
        "qoq_tone_drop_diff": qoq_tone_drop_diff,
        "opt_vs_trailing_4q_mean": opt_vs_trailing_4q_mean,
    }


def compute_embedding_drifts(
    prep_vec: Optional[np.ndarray],
    qa_vec: Optional[np.ndarray],
    prior_embeddings: Sequence[Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    """依嚴格早於本場之同公司歷史向量（由舊到新排序）計算 6 項核心語義偏移。"""
    prep_qa_div = cosine_distance(prep_vec, qa_vec)

    prev_prep = prior_embeddings[-1].get("prep_vec") if prior_embeddings else None
    prev_qa = prior_embeddings[-1].get("qa_vec") if prior_embeddings else None
    qoq_prep = cosine_distance(prep_vec, prev_prep)
    qoq_qa = cosine_distance(qa_vec, prev_qa)

    yoy_prep = (
        cosine_distance(prep_vec, prior_embeddings[-4].get("prep_vec"))
        if len(prior_embeddings) >= 4
        else None
    )

    past4_prep = [r["prep_vec"] for r in prior_embeddings[-4:] if r.get("prep_vec") is not None]
    prep_drift_4q = (
        cosine_distance(prep_vec, compute_centroid(past4_prep))
        if (prep_vec is not None and len(past4_prep) >= RADAR_RULES.trailing_quarters_min)
        else None
    )

    past4_qa = [r["qa_vec"] for r in prior_embeddings[-4:] if r.get("qa_vec") is not None]
    qa_drift_4q = (
        cosine_distance(qa_vec, compute_centroid(past4_qa))
        if (qa_vec is not None and len(past4_qa) >= RADAR_RULES.trailing_quarters_min)
        else None
    )

    return {
        "prep_qa_divergence": prep_qa_div,
        "qoq_prep_drift": qoq_prep,
        "qoq_qa_drift": qoq_qa,
        "yoy_prep_drift": yoy_prep,
        "prep_drift_vs_4q_centroid": prep_drift_4q,
        "qa_drift_vs_4q_centroid": qa_drift_4q,
    }


def compute_causal_pr(value: Optional[float], hist_values: np.ndarray) -> Optional[float]:
    """計算單一數值在歷史樣本中的經驗百分位 PR（0.0–100.0）。"""
    if not _is_finite(value) or hist_values.size < RADAR_RULES.causal_min_history:
        return None
    return round(float(np.mean(hist_values <= float(value)) * 100.0), 2)


def evaluate_causal_ranking(
    current: Dict[str, Any],
    causal_window_rows: Sequence[Dict[str, Any]],
) -> RankingEvaluation:
    """根據嚴格早於本場之過去 240 場窗口，計算各指標 PR 值與四級燈號。"""
    win_n = len(causal_window_rows)
    opt_4q_val = current.get("opt_vs_trailing_4q_mean")
    amb_val = current.get("ambiguity_score")
    evas_val = current.get("qa_evasiveness")
    drift_4q_val = current.get("prep_drift_vs_4q_centroid")
    qoq_drift_val = current.get("qoq_prep_drift")

    is_cold_start = not _is_finite(opt_4q_val)

    hist_opt_4q = _valid_float_array([r.get("opt_vs_trailing_4q_mean") for r in causal_window_rows])
    hist_amb = _valid_float_array([r.get("ambiguity_score") for r in causal_window_rows])
    hist_evas = _valid_float_array([r.get("qa_evasiveness") for r in causal_window_rows])
    hist_drift_4q = _valid_float_array([r.get("prep_drift_vs_4q_centroid") for r in causal_window_rows])
    hist_qoq_drift = _valid_float_array([r.get("qoq_prep_drift") for r in causal_window_rows])

    pr_opt_4q = compute_causal_pr(opt_4q_val, hist_opt_4q)
    pr_amb = compute_causal_pr(amb_val, hist_amb)
    pr_evas = compute_causal_pr(evas_val, hist_evas)
    pr_drift_4q = compute_causal_pr(drift_4q_val, hist_drift_4q)
    pr_qoq_drift = compute_causal_pr(qoq_drift_val, hist_qoq_drift)

    flags: List[str] = []
    if win_n < RADAR_RULES.causal_min_history:
        if is_cold_start:
            flags.append("COLD_START_NO_TRAILING_4Q")
        flags.append("INSUFFICIENT_MARKET_WINDOW")
        return RankingEvaluation(
            pr_opt_vs_4q=pr_opt_4q,
            pr_ambiguity=pr_amb,
            pr_evasiveness=pr_evas,
            pr_prep_drift_4q=pr_drift_4q,
            pr_qoq_prep_drift=pr_qoq_drift,
            pr_window_n=win_n,
            tier=TIER_COLD_START if is_cold_start else TIER_NEUTRAL,
            flags=tuple(flags),
            is_cold_start=is_cold_start,
        )

    # 直接以 np.quantile 嚴格比對臨界值（與 OOS 回測 100% 等價）
    amb_high = (
        _is_finite(amb_val)
        and hist_amb.size >= RADAR_RULES.causal_min_history
        and float(amb_val) >= float(np.quantile(hist_amb, RADAR_RULES.red_amb_pr / 100.0))
    )
    evas_high = (
        _is_finite(evas_val)
        and hist_evas.size >= RADAR_RULES.causal_min_history
        and float(evas_val) >= float(np.quantile(hist_evas, RADAR_RULES.red_evas_pr / 100.0))
    )
    drift_4q_high = (
        _is_finite(drift_4q_val)
        and hist_drift_4q.size >= RADAR_RULES.causal_min_history
        and float(drift_4q_val) >= float(np.quantile(hist_drift_4q, RADAR_RULES.yellow_drift_pr / 100.0))
    )
    qoq_drift_high = (
        _is_finite(qoq_drift_val)
        and hist_qoq_drift.size >= RADAR_RULES.causal_min_history
        and float(qoq_drift_val) >= float(np.quantile(hist_qoq_drift, RADAR_RULES.yellow_drift_pr / 100.0))
    )

    if amb_high:
        flags.append("HIGH_AMBIGUITY_P85")
    if evas_high:
        flags.append("HIGH_EVASIVENESS_P85")
    if drift_4q_high or qoq_drift_high:
        flags.append("NARRATIVE_SHIFT_HIGH_P85")

    # 冷啟動（新公司缺少前 2 季歷史）：不給綠燈，僅檢核雙高紅燈
    if is_cold_start:
        flags.append("COLD_START_NO_TRAILING_4Q")
        tier = TIER_RED if (amb_high and evas_high) else TIER_COLD_START
        return RankingEvaluation(
            pr_opt_vs_4q=None,
            pr_ambiguity=pr_amb,
            pr_evasiveness=pr_evas,
            pr_prep_drift_4q=pr_drift_4q,
            pr_qoq_prep_drift=pr_qoq_drift,
            pr_window_n=win_n,
            tier=tier,
            flags=tuple(flags),
            is_cold_start=True,
        )

    opt_top20 = (
        hist_opt_4q.size >= RADAR_RULES.causal_min_history
        and float(opt_4q_val) >= float(np.quantile(hist_opt_4q, RADAR_RULES.green_opt_vs_4q_pr / 100.0))
    )
    opt_bot20 = (
        hist_opt_4q.size >= RADAR_RULES.causal_min_history
        and float(opt_4q_val) <= float(np.quantile(hist_opt_4q, RADAR_RULES.red_opt_vs_4q_pr / 100.0))
    )

    if opt_top20:
        flags.append("TONE_INFLECTION_TOP20")
    if opt_bot20:
        flags.append("TONE_DETERIORATION_BOT20")

    # 四級燈號優先順序：綠燈（已過濾高模糊/高閃躲）> 紅燈 > 黃燈（敘事突變）> 中性
    if opt_top20 and (not amb_high) and (not evas_high):
        tier = TIER_GREEN
    elif opt_bot20 or (amb_high and evas_high):
        tier = TIER_RED
    elif drift_4q_high or qoq_drift_high:
        tier = TIER_YELLOW
    else:
        tier = TIER_NEUTRAL

    return RankingEvaluation(
        pr_opt_vs_4q=pr_opt_4q,
        pr_ambiguity=pr_amb,
        pr_evasiveness=pr_evas,
        pr_prep_drift_4q=pr_drift_4q,
        pr_qoq_prep_drift=pr_qoq_drift,
        pr_window_n=win_n,
        tier=tier,
        flags=tuple(flags),
        is_cold_start=False,
    )


def backfill_historical_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """依嚴格時間序批次為全歷史表回補過去 240 場因果 PR 值與四級燈號（零前視）。"""
    ordered = df.sort_values(["call_date", "event_id"]).reset_index(drop=True).copy()
    n = len(ordered)
    dates = ordered["call_date"].astype(str).to_numpy()

    opt4q = ordered["opt_vs_trailing_4q_mean"].to_numpy(dtype=np.float64)
    amb = ordered["ambiguity_score"].to_numpy(dtype=np.float64)
    evas = ordered["qa_evasiveness"].to_numpy(dtype=np.float64)
    d4q = ordered["prep_drift_vs_4q_centroid"].to_numpy(dtype=np.float64)
    dqoq = ordered["qoq_prep_drift"].to_numpy(dtype=np.float64)

    records_cache = [
        {
            "opt_vs_trailing_4q_mean": None if np.isnan(opt4q[i]) else float(opt4q[i]),
            "ambiguity_score": None if np.isnan(amb[i]) else float(amb[i]),
            "qa_evasiveness": None if np.isnan(evas[i]) else float(evas[i]),
            "prep_drift_vs_4q_centroid": None if np.isnan(d4q[i]) else float(d4q[i]),
            "qoq_prep_drift": None if np.isnan(dqoq[i]) else float(dqoq[i]),
        }
        for i in range(n)
    ]

    results: List[RankingEvaluation] = []
    # 維護嚴格早於當前日期之起訖指標（因已依 call_date 遞增排序，O(N) 即可找出 < d 邊界）
    strict_end = 0
    lookback = RADAR_RULES.causal_lookback_calls

    for i in range(n):
        d = dates[i]
        while strict_end < i and dates[strict_end] < d:
            strict_end += 1
        win_start = max(0, strict_end - lookback)
        window_rows = records_cache[win_start:strict_end]
        ev = evaluate_causal_ranking(records_cache[i], window_rows)
        results.append(ev)

    ordered["pr_opt_vs_4q"] = [r.pr_opt_vs_4q for r in results]
    ordered["pr_ambiguity"] = [r.pr_ambiguity for r in results]
    ordered["pr_evasiveness"] = [r.pr_evasiveness for r in results]
    ordered["pr_prep_drift_4q"] = [r.pr_prep_drift_4q for r in results]
    ordered["pr_qoq_prep_drift"] = [r.pr_qoq_prep_drift for r in results]
    ordered["pr_window_n"] = [r.pr_window_n for r in results]
    ordered["tier"] = [r.tier for r in results]
    ordered["tier_flags_json"] = [json.dumps(list(r.flags)) for r in results]
    ordered["is_cold_start"] = [r.is_cold_start for r in results]
    return ordered
