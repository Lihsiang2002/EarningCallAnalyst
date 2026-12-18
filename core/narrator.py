"""Stage 2 繁體中文白話解讀 AI 模組（Grounded Narrator）。

核心紀律：
1. 只讀取 Stage 1 算完之確定性 JSON（本季分數、240 場 PR 值、四級燈號、還原原句）
   加上該公司上一季歷史對照，嚴禁讀取未經驗證之外部資訊或推翻燈號。
2. 生成結果自動寫入 plain_reports 永久快取，所有使用者重複瀏覽皆為 0 API 費用。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import Engine

from config.settings import MODEL_LOCK, TIER_META
from core.db import (
    get_call_by_id,
    get_company_history,
    get_plain_report,
    save_plain_report,
)
from core.scoring import call_with_retry, create_openai_client, load_yaml_prompt


NARRATOR_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "earnings_plain_report_v1",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "headline": {
                    "type": "string",
                    "description": "一句話白話總評（繁體中文，不超過 45 字），直接呼應燈號與核心原因。",
                },
                "score_breakdown": {
                    "type": "string",
                    "description": "2-3 句繁體中文，白話拆解為何獲得這些分數、240 場 PR 值與四級燈號。",
                },
                "qoq_shift_analysis": {
                    "type": "string",
                    "description": "2-3 句繁體中文，對照上一季與本季的語氣及敘事偏移（若冷啟動則誠實說明無前季基準）。",
                },
                "bullish_signals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote_en": {"type": "string"},
                            "section": {"type": "string"},
                            "explanation_zh": {"type": "string"},
                        },
                        "required": ["quote_en", "section", "explanation_zh"],
                        "additionalProperties": False,
                    },
                },
                "warning_signals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote_en": {"type": "string"},
                            "section": {"type": "string"},
                            "explanation_zh": {"type": "string"},
                        },
                        "required": ["quote_en", "section", "explanation_zh"],
                        "additionalProperties": False,
                    },
                },
                "bottom_line_note": {
                    "type": "string",
                    "description": "1-2 句客觀研究觀察建議與風險提醒（嚴禁出現建議買進/賣出等投顧喊單措辭）。",
                },
            },
            "required": [
                "headline",
                "score_breakdown",
                "qoq_shift_analysis",
                "bullish_signals",
                "warning_signals",
                "bottom_line_note",
            ],
            "additionalProperties": False,
        },
    },
}


def _is_duplicate_quote(candidate: str, existing_items: List[Dict[str, str]]) -> bool:
    """正規化引號與標點後比對關鍵詞重疊，避免 v2 原句與補抽原句因前綴詞或彎引號而重複。"""
    def _words(s: str) -> set[str]:
        cleaned = (s or "").lower().replace("’", "'").replace("“", '"').replace("”", '"')
        return {w for w in "".join(ch if ch.isalnum() or ch == "'" else " " for ch in cleaned).split() if len(w) > 2}

    cand_words = _words(candidate)
    if not cand_words:
        return True
    for item in existing_items:
        ex_words = _words(item.get("text", ""))
        if not ex_words:
            continue
        overlap = len(cand_words & ex_words) / min(len(cand_words), len(ex_words))
        if overlap >= 0.70:
            return True
    return False


def _parse_json_safe(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _fmt_pr(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        return f"PR {float(val):.1f}"
    except (TypeError, ValueError):
        return "N/A"


def build_exact_trigger_reason(
    tier: str,
    flags: List[str],
    current_row: Dict[str, Any],
) -> str:
    """依實際觸發之 flags 與數值產出零矛盾的確定性燈號原因，杜絕 Narrator AI 誤判。"""
    flag_set = set(flags)
    opt_4q = current_row.get("opt_vs_trailing_4q_mean")
    pr_opt = _fmt_pr(current_row.get("pr_opt_vs_4q"))
    pr_amb = _fmt_pr(current_row.get("pr_ambiguity"))
    pr_evas = _fmt_pr(current_row.get("pr_evasiveness"))
    pr_d4q = _fmt_pr(current_row.get("pr_prep_drift_4q"))
    pr_dqoq = _fmt_pr(current_row.get("pr_qoq_prep_drift"))

    opt_str = f"{float(opt_4q):+.2f}" if opt_4q is not None else "N/A"

    if tier == "GREEN_CANDIDATE":
        return (
            f"本季語氣較自身過去四季平均顯著改善（{opt_str}，近 240 場 {pr_opt}，位居前 20%），"
            f"且模糊度（{pr_amb}）與 Q&A 閃躲度（{pr_evas}）皆未觸發紅燈，因此列為優先觀察候選。"
        )
    if tier == "RED_FLAG":
        has_dual_red = "HIGH_AMBIGUITY_P85" in flag_set and "HIGH_EVASIVENESS_P85" in flag_set
        has_tone_drop = "TONE_DETERIORATION_BOT20" in flag_set
        if has_dual_red and not has_tone_drop:
            tone_note = (
                f"雖然本季語氣較自身過去四季回升（{opt_str}，{pr_opt}），但"
                if (opt_4q is not None and float(opt_4q) > 0)
                else f"本季語氣較過去四季變化為 {opt_str}（{pr_opt}），且"
            )
            return (
                f"{tone_note}同時觸發「高模糊度（{pr_amb}）」與「Q&A 高閃躲度（{pr_evas}）」雙紅燈，"
                f"管理層說法透明度偏低，因此列為警戒避雷（切勿描述為語氣轉弱）。"
            )
        if has_tone_drop and has_dual_red:
            return (
                f"本季語氣較自身過去四季顯著轉弱（{opt_str}，{pr_opt}，落入後 20%），"
                f"且同時觸發高模糊度（{pr_amb}）與 Q&A 高閃躲度（{pr_evas}）雙紅燈，因此列為警戒避雷。"
            )
        return (
            f"本季語氣較自身過去四季顯著轉弱（{opt_str}，近 240 場 {pr_opt}，落入後 20%），"
            f"因此列為警戒避雷。"
        )
    if tier == "YELLOW_SHIFT":
        return (
            f"本季語氣改善幅度和透明度屬中性（語氣較近 4 季 {opt_str}，{pr_opt}），"
            f"但管理層談話主題與過去四季出現顯著語義偏移（4 季質心偏移 {pr_d4q}、跨季偏移 {pr_dqoq}），"
            f"代表公司核心敘事出現轉折，因此列為敘事突變觀察。"
        )
    if tier == "COLD_START":
        return (
            f"資料庫尚缺少該公司過去四季歷史基線，無法計算自身語氣轉折；"
            f"當季模糊度為 {pr_amb}、Q&A 閃躲度為 {pr_evas}，僅供初次建檔觀察。"
        )
    return (
        f"本季語氣較自身過去四季變化為 {opt_str}（近 240 場 {pr_opt}），"
        f"模糊度（{pr_amb}）、閃躲度（{pr_evas}）與敘事偏移（{pr_d4q}）皆未觸發異常門檻，屬常態中性。"
    )


def build_narrator_payload(
    current_row: Dict[str, Any],
    prev_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """組裝交給 Stage 2 Narrator AI 的嚴格結構化輸入 JSON（本季確定性結果 + 上季對照）。"""
    tier = str(current_row.get("tier") or "NEUTRAL")
    tier_info = TIER_META.get(tier, {})
    flags = _parse_json_safe(current_row.get("tier_flags_json"), [])
    extra_quotes = _parse_json_safe(current_row.get("extra_quotes_json"), None)
    exact_reason = build_exact_trigger_reason(tier, flags, current_row)

    opt_score = current_row.get("optimism_score")
    opt_vs_4q = current_row.get("opt_vs_trailing_4q_mean")
    trailing_4q_mean = (
        round(float(opt_score) - float(opt_vs_4q), 2)
        if (opt_score is not None and opt_vs_4q is not None)
        else None
    )

    bullish_list: List[Dict[str, str]] = []
    warning_list: List[Dict[str, str]] = []

    if isinstance(extra_quotes, dict) and (
        extra_quotes.get("bullish_quotes") or extra_quotes.get("warning_quotes")
    ):
        for q in extra_quotes.get("bullish_quotes") or []:
            bullish_list.append(
                {
                    "section": str(q.get("section") or "PREPARED"),
                    "speaker": str(q.get("speaker") or "Management"),
                    "text": str(q.get("text") or ""),
                }
            )
        for q in extra_quotes.get("warning_quotes") or []:
            warning_list.append(
                {
                    "section": str(q.get("section") or "QA"),
                    "speaker": str(q.get("speaker") or "Management"),
                    "text": str(q.get("text") or ""),
                }
            )

    # 確保 v2 還原後的基礎看多／警戒原句一定納入
    base_opt = str(current_row.get("optimistic_quote_raw") or current_row.get("optimistic_quote_anon") or "").strip()
    if base_opt and not _is_duplicate_quote(base_opt, bullish_list):
        bullish_list.insert(0, {"section": "PREPARED", "speaker": "Management", "text": base_opt})

    base_evas = str(current_row.get("evasive_quote_raw") or current_row.get("evasive_quote_anon") or "").strip()
    if base_evas and not _is_duplicate_quote(base_evas, warning_list):
        warning_list.insert(0, {"section": "QA", "speaker": "Management", "text": base_evas})

    prev_ctx: Optional[Dict[str, Any]] = None
    if prev_row:
        prev_ctx = {
            "event_id": prev_row.get("event_id"),
            "fiscal_period": f"{prev_row.get('year')} Q{prev_row.get('quarter')}",
            "call_date": prev_row.get("call_date"),
            "tier": prev_row.get("tier"),
            "optimism_score": prev_row.get("optimism_score"),
            "qa_tone_drop": prev_row.get("qa_tone_drop"),
            "ambiguity_score": prev_row.get("ambiguity_score"),
            "qa_evasiveness": prev_row.get("qa_evasiveness"),
            "brief_rationale": prev_row.get("brief_rationale"),
            "optimistic_quote_raw": prev_row.get("optimistic_quote_raw") or prev_row.get("optimistic_quote_anon"),
            "evasive_quote_raw": prev_row.get("evasive_quote_raw") or prev_row.get("evasive_quote_anon"),
        }

    return {
        "meta": {
            "event_id": current_row.get("event_id"),
            "symbol": current_row.get("symbol"),
            "company_name": current_row.get("company_name") or current_row.get("symbol"),
            "gics_sector": current_row.get("gics_sector") or "Unknown",
            "fiscal_period": f"{current_row.get('year')} Q{current_row.get('quarter')}",
            "call_date": current_row.get("call_date"),
        },
        "verdict": {
            "tier": tier,
            "tier_label_zh": tier_info.get("label_zh", tier),
            "exact_trigger_reason_zh": exact_reason,
            "flags": flags,
            "is_cold_start": bool(current_row.get("is_cold_start", False)),
            "pr_window_n": int(current_row.get("pr_window_n") or 0),
        },
        "scores_and_pr_240": {
            "prepared_optimism": current_row.get("prepared_optimism"),
            "qa_optimism": current_row.get("qa_optimism"),
            "optimism_score": current_row.get("optimism_score"),
            "trailing_4q_mean_optimism": trailing_4q_mean,
            "qa_tone_drop": current_row.get("qa_tone_drop"),
            "guidance_revision": current_row.get("guidance_revision"),
            "qoq_opt_diff": current_row.get("qoq_opt_diff"),
            "opt_vs_trailing_4q_mean": {
                "value": current_row.get("opt_vs_trailing_4q_mean"),
                "pr_240": current_row.get("pr_opt_vs_4q"),
            },
            "ambiguity_score": {
                "value": current_row.get("ambiguity_score"),
                "pr_240": current_row.get("pr_ambiguity"),
            },
            "qa_evasiveness": {
                "value": current_row.get("qa_evasiveness"),
                "pr_240": current_row.get("pr_evasiveness"),
            },
            "prep_drift_vs_4q_centroid": {
                "value": current_row.get("prep_drift_vs_4q_centroid"),
                "pr_240": current_row.get("pr_prep_drift_4q"),
            },
            "qoq_prep_drift": {
                "value": current_row.get("qoq_prep_drift"),
                "pr_240": current_row.get("pr_qoq_prep_drift"),
            },
        },
        "current_evidence": {
            "brief_rationale_en": current_row.get("brief_rationale") or "",
            "bullish_quotes": bullish_list[:3],
            "warning_quotes": warning_list[:3],
        },
        "previous_quarter_context": prev_ctx,
    }


def validate_narrator_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Fail-Fast 檢查 Stage 2 白話報告必要欄位完整。"""
    required = (
        "headline",
        "score_breakdown",
        "qoq_shift_analysis",
        "bullish_signals",
        "warning_signals",
        "bottom_line_note",
    )
    missing = [k for k in required if k not in report]
    if missing:
        raise ValueError(f"Narrator 白話報告缺少欄位：{missing}")
    return report


def generate_plain_report(
    engine: Optional[Engine],
    event_id: str,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
    force_refresh: bool = False,
    persist: bool = True,
    current_row_override: Optional[Dict[str, Any]] = None,
    prev_row_override: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool, int]:
    """產出或讀取單場繁體中文白話報告。

    Returns:
        (report_dict, from_cache, total_tokens)
    """
    if persist and not force_refresh and engine is not None:
        cached = get_plain_report(engine, event_id)
        if cached is not None:
            return cached["report"], True, 0

    current_row = current_row_override
    if current_row is None:
        if engine is None:
            raise ValueError("未提供 current_row_override 且 engine 為 None。")
        current_row = get_call_by_id(engine, event_id)
        if current_row is None:
            raise KeyError(f"資料庫找不到指定場次：{event_id}")

    prev_row = prev_row_override
    if prev_row is None and engine is not None:
        hist = get_company_history(
            engine,
            symbol=str(current_row["symbol"]),
            before_date=str(current_row["call_date"]),
            limit=1,
        )
        prev_row = hist[-1] if hist else None

    payload = build_narrator_payload(current_row, prev_row)
    prompt_cfg = load_yaml_prompt(MODEL_LOCK.narrator_prompt_path)
    user_msg = prompt_cfg["user_prompt_template"].format(
        payload_json=json.dumps(payload, ensure_ascii=False, indent=2)
    )

    cli = client or create_openai_client(api_key=api_key)
    resp = call_with_retry(
        lambda: cli.chat.completions.create(
            model=MODEL_LOCK.narrator_model,
            temperature=MODEL_LOCK.narrator_temperature,
            seed=MODEL_LOCK.score_seed,
            max_completion_tokens=MODEL_LOCK.narrator_max_tokens,
            response_format=NARRATOR_RESPONSE_FORMAT,
            messages=[
                {"role": "system", "content": prompt_cfg["system_prompt"]},
                {"role": "user", "content": user_msg},
            ],
        )
    )
    report = validate_narrator_report(json.loads(resp.choices[0].message.content or "{}"))
    usage = getattr(resp, "usage", None)
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
    model_used = str(getattr(resp, "model", MODEL_LOCK.narrator_model) or MODEL_LOCK.narrator_model)

    if persist and engine is not None:
        save_plain_report(
            engine,
            event_id=event_id,
            report=report,
            prompt_version=str(prompt_cfg["version"]),
            narrator_model=model_used,
        )

    return report, False, total_tokens
