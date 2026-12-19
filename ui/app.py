"""美股法說會語氣轉折與避雷雷達 V1 — 日期導向左右雙欄（Master–Detail）清爽介面。

設計原則：
1. 一進來預設停在「最新有法說會的日期」，左欄列當日法說會卡片，點一下右欄秒切白話報告。
2. 採用標準月曆選擇器（搭配 ◀/▶ 快速跳到前後有法說會日）；點到無場次日期明確提示「當日無法說會」。
3. 拿掉厚重側邊欄與雜亂大表格，近 8 季走勢圖與底層原始量化分數預設收折，保持主畫面極簡易讀。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import desc, select

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import (
    GUARDRAILS,
    TIER_COLD_START,
    TIER_GREEN,
    TIER_META,
    TIER_NEUTRAL,
    TIER_RED,
    TIER_YELLOW,
    load_env,
)
from core.adapters.paste_parser import build_incoming_from_paste
from core.db import (
    call_scores_table,
    check_and_increment_usage,
    count_table_rows,
    create_db_engine,
    get_call_by_id,
    get_company_history,
    get_plain_report,
    init_db,
)
from core.narrator import build_exact_trigger_reason, generate_plain_report
from core.pipeline import process_single_call


DISCLAIMER_ZH = (
    "免責聲明：本平台提供美股法說會公開文本之 AI 量化語義與歷史統計分位分析，"
    "所有燈號、PR 值與白話摘要僅供研究資訊參考，不構成任何投資買賣建議或收益保證。"
)

TIER_PRIORITY: Dict[str, int] = {
    TIER_GREEN: 0,
    TIER_RED: 1,
    TIER_YELLOW: 2,
    TIER_NEUTRAL: 3,
    TIER_COLD_START: 4,
}


def _bridge_streamlit_secrets() -> None:
    """將 Streamlit Cloud 的 st.secrets 橋接至 os.environ，與本機 .env 行為完全一致。"""
    try:
        for k in ("DATABASE_URL", "OPENAI_API_KEY", "PASTE_PASSCODE", "DAILY_SITE_PASTE_LIMIT", "DAILY_CLIENT_PASTE_LIMIT"):
            if not os.getenv(k) and k in st.secrets:
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass


@st.cache_resource
def _get_engine():
    _bridge_streamlit_secrets()
    load_env()
    eng = create_db_engine()
    init_db(eng)
    return eng


def _tier_badge(tier: str) -> str:
    meta = TIER_META.get(tier, {})
    return f"{meta.get('emoji', '')} {meta.get('label_zh', tier)}"


def _tier_emoji(tier: str) -> str:
    return TIER_META.get(tier, {}).get("emoji", "")


def _fmt_num(val: Any, digits: int = 1, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return f"{float(val):{'+' if signed else ''}.{digits}f}"


def _fmt_pr(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "無基準"
    return f"PR {float(val):.1f}"


def _get_available_dates(engine) -> List[str]:
    """取得資料庫中所有有法說會的日期（由舊到新排序）。"""
    with engine.connect() as conn:
        rows = conn.execute(
            select(call_scores_table.c.call_date)
            .distinct()
            .order_by(call_scores_table.c.call_date)
        ).all()
    return [str(r[0]) for r in rows if r[0]]


def _get_calls_in_date_range(
    engine,
    start_date: str,
    end_date: str,
    tier: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """查詢指定日期區間內的所有法說會（先依日期倒序，同日再依燈號優先序與改善 PR 排序）。"""
    stmt = select(call_scores_table).where(
        call_scores_table.c.call_date >= start_date,
        call_scores_table.c.call_date <= end_date,
    )
    if tier and tier != "ALL":
        stmt = stmt.where(call_scores_table.c.tier == tier)
    stmt = stmt.order_by(desc(call_scores_table.c.call_date), call_scores_table.c.event_id)

    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(stmt).mappings().all()]

    # 同日依 🟢 -> 🔴 -> 🟡 -> ⚪ -> 🧊 與改善 PR 排序，讓重點標的排最前面
    rows.sort(
        key=lambda r: (
            r["call_date"],
            -TIER_PRIORITY.get(str(r.get("tier")), 9),
            float(r["pr_opt_vs_4q"]) if r.get("pr_opt_vs_4q") is not None else -1.0,
        ),
        reverse=True,
    )
    return rows


def _nearest_prev_date(avail_dates: List[str], target_iso: str) -> Optional[str]:
    prevs = [d for d in avail_dates if d < target_iso]
    return prevs[-1] if prevs else None


def _nearest_next_date(avail_dates: List[str], target_iso: str) -> Optional[str]:
    nexts = [d for d in avail_dates if d > target_iso]
    return nexts[0] if nexts else None


def _render_trend_chart(history_rows: List[Dict[str, Any]], symbol: str) -> None:
    if len(history_rows) < 2:
        st.caption("目前歷史場次不足 2 季，尚無法繪製趨勢折線圖。")
        return
    labels = [f"{r['year']} Q{r['quarter']}" for r in history_rows]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["prepared_optimism"] for r in history_rows],
            mode="lines+markers",
            name="講稿樂觀 (Prepared)",
            line={"color": "#2563eb", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["qa_optimism"] for r in history_rows],
            mode="lines+markers",
            name="問答樂觀 (Q&A)",
            line={"color": "#f59e0b", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["optimism_score"] for r in history_rows],
            mode="lines+markers",
            name="綜合樂觀",
            line={"color": "#10b981", "width": 3, "dash": "dot"},
            customdata=[_tier_badge(str(r.get("tier"))) for r in history_rows],
            hovertemplate="%{x}<br>綜合樂觀: %{y:.1f}<br>燈號: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{symbol} 近 {len(history_rows)} 季法說會語氣走勢",
        yaxis_title="樂觀分數 (0–100)",
        height=290,
        margin={"l": 16, "r": 16, "t": 42, "b": 16},
        legend={"orientation": "h", "y": 1.14},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_detail_panel(
    engine,
    call_row: Dict[str, Any],
    report: Optional[Dict[str, Any]],
    from_cache: bool = True,
    allow_generate_btn: bool = True,
) -> None:
    """右欄主報告區：精簡 4 指標卡 ＋ 繁中白話簡報 ＋ 預設收折之走勢圖與完整量化分數。"""
    tier = str(call_row.get("tier") or TIER_NEUTRAL)
    flags = json.loads(call_row.get("tier_flags_json") or "[]")
    exact_reason = build_exact_trigger_reason(tier, flags, call_row)

    co_name = call_row.get("company_name") or call_row["symbol"]
    st.markdown(f"### {_tier_badge(tier)} ｜ `{call_row['symbol']}` {co_name}")
    st.caption(
        f"財季：{call_row['year']} Q{call_row['quarter']} ｜ 法說會日：{call_row['call_date']} ｜ "
        f"產業：{call_row.get('gics_sector') or '—'} ｜ 參考窗口：過去 {call_row.get('pr_window_n', 0)} 場"
    )

    if tier == TIER_GREEN:
        st.success(exact_reason)
    elif tier == TIER_RED:
        st.error(exact_reason)
    elif tier == TIER_YELLOW:
        st.warning(exact_reason)
    else:
        st.info(exact_reason)

    # 第一層：4 張精簡核心指標卡
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "較近 4 季改善",
        _fmt_num(call_row.get("opt_vs_trailing_4q_mean"), 2, signed=True),
        _fmt_pr(call_row.get("pr_opt_vs_4q")),
    )
    m2.metric(
        "回答模糊度",
        _fmt_num(call_row.get("ambiguity_score"), 0),
        _fmt_pr(call_row.get("pr_ambiguity")),
        delta_color="inverse",
    )
    m3.metric(
        "Q&A 閃躲度",
        _fmt_num(call_row.get("qa_evasiveness"), 0),
        _fmt_pr(call_row.get("pr_evasiveness")),
        delta_color="inverse",
    )
    m4.metric(
        "4 季敘事偏移",
        _fmt_num(call_row.get("prep_drift_vs_4q_centroid"), 3),
        _fmt_pr(call_row.get("pr_prep_drift_4q")),
    )

    st.divider()

    # Stage 2 繁體中文白話簡報卡（已快取即秒顯示；未快取先顯示還原英文原句＋按需生成按鈕）
    if report:
        tag = "已快取・0 費用" if from_cache else "本次即時生成"
        st.markdown(f"#### 📝 白話研究簡報（{tag}）")
        st.markdown(f"**總評**：{report.get('headline', '')}")
        st.markdown(f"**得分與燈號拆解**：{report.get('score_breakdown', '')}")
        st.markdown(f"**與上一季轉向對比**：{report.get('qoq_shift_analysis', '')}")

        c_pos, c_warn = st.columns(2)
        with c_pos:
            st.markdown("**🟢 看多／正向承諾原句**")
            for item in report.get("bullish_signals") or []:
                st.markdown(
                    f"> *\"{item.get('quote_en', '')}\"*  \n"
                    f"> `[{item.get('section', '')}]` {item.get('explanation_zh', '')}"
                )
        with c_warn:
            st.markdown("**🔴 警戒／留意原句**")
            for item in report.get("warning_signals") or []:
                st.markdown(
                    f"> *\"{item.get('quote_en', '')}\"*  \n"
                    f"> `[{item.get('section', '')}]` {item.get('explanation_zh', '')}"
                )

        st.info(f"**觀察結論**：{report.get('bottom_line_note', '')}")
    else:
        st.markdown("#### 📌 還原後關鍵英文原句")
        c_pos, c_warn = st.columns(2)
        with c_pos:
            st.markdown("**🟢 看多承諾句**")
            st.markdown(f"> *\"{call_row.get('optimistic_quote_raw') or call_row.get('optimistic_quote_anon') or '—'}\"*")
        with c_warn:
            st.markdown("**🔴 警戒／閃躲句**")
            st.markdown(f"> *\"{call_row.get('evasive_quote_raw') or call_row.get('evasive_quote_anon') or '—'}\"*")
        if call_row.get("brief_rationale"):
            st.caption(f"英文摘要：{call_row['brief_rationale']}")

        if allow_generate_btn:
            if st.button(
                "✨ 生成此場繁體中文白話報告（寫入永久快取，約台幣 0.02 元）",
                key=f"gen_rep_{call_row['event_id']}",
                type="primary",
            ):
                with st.spinner("正在生成繁中白話報告..."):
                    try:
                        _, _, tok = generate_plain_report(engine, call_row["event_id"], persist=True)
                        st.success(f"已完成並快取（耗用 {tok:,} tokens）")
                        st.rerun()
                    except Exception as exc:
                        if "401" in str(exc) and "IP" in str(exc):
                            st.info("雲端公開站目前採每日排程預生成快取模式，暫不開放現場重算舊場次；如需即時分析請使用右上角「🧪 貼上分析」並輸入自己的 OpenAI Key。")
                        else:
                            st.error(f"生成失敗：{exc}")

    # 預設收折：近 8 季走勢圖 ＋ 完整底層量化分數
    with st.expander("📈 展開近 8 季語氣走勢圖", expanded=False):
        hist_8 = get_company_history(engine, call_row["symbol"], limit=8)
        _render_trend_chart(hist_8, call_row["symbol"])

    with st.expander("🔍 展開完整量化原始分數細節", expanded=False):
        detail_df = pd.DataFrame(
            [
                ("講稿樂觀度 (prepared_optimism)", _fmt_num(call_row.get("prepared_optimism"), 1)),
                ("問答樂觀度 (qa_optimism)", _fmt_num(call_row.get("qa_optimism"), 1)),
                ("綜合樂觀度 (optimism_score)", _fmt_num(call_row.get("optimism_score"), 1)),
                ("講稿→Q&A 落差 (qa_tone_drop)", _fmt_num(call_row.get("qa_tone_drop"), 1, signed=True)),
                ("財測指引方向 (-2 ~ +2)", _fmt_num(call_row.get("guidance_revision"), 0, signed=True)),
                ("較上一季語氣變化 (qoq_opt_diff)", _fmt_num(call_row.get("qoq_opt_diff"), 2, signed=True)),
                ("跨季講稿偏移 (qoq_prep_drift)", f"{_fmt_num(call_row.get('qoq_prep_drift'), 4)} ({_fmt_pr(call_row.get('pr_qoq_prep_drift'))})"),
                ("跨年同季偏移 (yoy_prep_drift)", _fmt_num(call_row.get("yoy_prep_drift"), 4)),
                ("講稿 vs Q&A 語義背離", _fmt_num(call_row.get("prep_qa_divergence"), 4)),
                ("評分模型快照", f"{call_row.get('model_snapshot')} ({call_row.get('prompt_version')})"),
            ],
            columns=["指標", "數值"],
        )
        st.dataframe(detail_df, use_container_width=True, hide_index=True)


def _render_paste_mode(engine) -> None:
    """獨立「貼上任意逐字稿即時分析」模式，不干擾主瀏覽畫面。"""
    st.subheader("🧪 貼上任意美股法說會逐字稿即時分析")
    st.caption(
        f"字數範圍：{GUARDRAILS.min_paste_chars:,}–{GUARDRAILS.max_paste_chars:,} 字元；"
        "將即時對照資料庫過去 240 場因果分位產出燈號與繁中白話報告。"
    )

    with st.expander("🔑 自帶 OpenAI Key（BYOK）或管理員解鎖（選填）", expanded=False):
        byok_key = st.text_input("你的 OpenAI API Key（不佔免費額度、不儲存）", type="password").strip()
        passcode_input = st.text_input("管理員解鎖密碼（選填）", type="password").strip()

    expected_pass = (os.getenv("PASTE_PASSCODE") or "").strip()
    is_admin = bool(expected_pass and passcode_input == expected_pass)

    with st.form("paste_analyze_form"):
        p1, p2, p3, p4, p5 = st.columns([1.2, 2, 1, 1, 1.3])
        p_sym = p1.text_input("股票代碼 *", value="AAPL").strip().upper()
        p_co = p2.text_input("公司名稱（選填）", value="")
        p_yr = int(p3.number_input("財年", min_value=2016, max_value=2035, value=date.today().year))
        p_qtr = int(p4.selectbox("季度", options=[1, 2, 3, 4], index=0))
        p_date = p5.date_input("法說會日期", value=date.today()).strftime("%Y-%m-%d")

        raw_text = st.text_area(
            "貼上逐字稿原文（支援含講者名或純文字段落）*",
            height=240,
            placeholder="Tim Cook - CEO: Good afternoon everyone...\nOperator: We will now begin the question-and-answer session...",
        )
        persist_opt = st.checkbox("同時寫入正式資料庫（僅管理員解鎖後可用）", value=False, disabled=not is_admin)
        submitted = st.form_submit_button("🚀 開始分析", type="primary")

    if not submitted:
        return

    try:
        incoming = build_incoming_from_paste(
            raw_text=raw_text,
            symbol=p_sym,
            year=p_yr,
            quarter=p_qtr,
            call_date=p_date,
            company_name=p_co,
            source="web_paste",
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    if not byok_key and not is_admin:
        c_lim = int(os.getenv("DAILY_CLIENT_PASTE_LIMIT") or GUARDRAILS.default_daily_client_limit)
        s_lim = int(os.getenv("DAILY_SITE_PASTE_LIMIT") or GUARDRAILS.default_daily_site_limit)
        allowed, msg, used_c, used_s = check_and_increment_usage(
            engine,
            client_hash=st.session_state["client_id"],
            usage_date=date.today().isoformat(),
            client_limit=c_lim,
            site_limit=s_lim,
        )
        if not allowed:
            st.error(msg)
            return
        st.caption(f"今日免費試用額度：{used_c}/{c_lim}（全站 {used_s}/{s_lim}）")

    with st.spinner("正在清洗文本、執行 Stage 1 評分與向量、240 場評級與 Stage 2 白話報告..."):
        try:
            res = process_single_call(
                engine=engine,
                incoming=incoming,
                api_key=byok_key or None,
                persist=bool(is_admin and persist_opt),
                generate_report=True,
                fetch_extra_quotes=True,
            )
            st.success(
                f"分析完成（{'已入庫' if res.persisted else '試算模式，未寫入資料庫'}）｜"
                f"耗用 {sum(res.tokens_used.values()):,} tokens"
            )
            _render_detail_panel(
                engine,
                res.call_score,
                res.plain_report,
                from_cache=res.report_from_cache,
                allow_generate_btn=False,
            )
        except Exception as exc:
            st.error(f"分析失敗：{exc}")


def main() -> None:
    st.set_page_config(
        page_title="EarningCallAnalyst｜美股法說會語氣雷達",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    engine = _get_engine()
    avail_dates = _get_available_dates(engine)
    latest_date_str = avail_dates[-1] if avail_dates else date.today().isoformat()
    latest_date_obj = date.fromisoformat(latest_date_str)
    counts = count_table_rows(engine)

    # 初始化 session_state（預設停在最新有法說會的那一天）
    if "selected_date" not in st.session_state:
        st.session_state["selected_date"] = latest_date_obj
    if "selected_event_id" not in st.session_state:
        st.session_state["selected_event_id"] = ""
    if "client_id" not in st.session_state:
        st.session_state["client_id"] = hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:16]

    # 頂部單行清爽標題列 ＋ 模式切換
    h1, h2 = st.columns([3.5, 1.5])
    with h1:
        st.markdown("## 📡 美股法說會語氣雷達")
        st.caption(f"共收錄 {counts['call_scores']:,} 場美股法說會（最新至 {latest_date_str}）｜240 場嚴格因果分位")
    with h2:
        mode = st.segmented_control(
            "模式",
            options=["📅 日期雷達", "🧪 貼上分析"],
            default="📅 日期雷達",
            label_visibility="collapsed",
        ) or "📅 日期雷達"

    if mode == "🧪 貼上分析":
        st.divider()
        _render_paste_mode(engine)
        st.divider()
        st.caption(DISCLAIMER_ZH)
        return

    # ==================== 日期與搜尋控制列 ====================
    cur_date_iso = st.session_state["selected_date"].isoformat()
    prev_avail = _nearest_prev_date(avail_dates, cur_date_iso)
    next_avail = _nearest_next_date(avail_dates, cur_date_iso)

    def _jump_to(iso_str: str) -> None:
        st.session_state["selected_date"] = date.fromisoformat(iso_str)
        st.session_state["selected_event_id"] = ""

    c_prev, c_cal, c_next, c_range, c_tier, c_sym = st.columns([0.9, 1.6, 0.9, 1.1, 1.3, 1.5])
    with c_prev:
        st.write("")
        st.button(
            "◀ 前一場日",
            use_container_width=True,
            disabled=prev_avail is None,
            on_click=_jump_to,
            args=(prev_avail,) if prev_avail else (),
        )
    with c_cal:
        picked_date = st.date_input(
            "📅 選擇日期（標準月曆）",
            key="selected_date",
            min_value=date.fromisoformat(avail_dates[0]) if avail_dates else date(2016, 1, 1),
            max_value=max(latest_date_obj, date.today()),
        )
    with c_next:
        st.write("")
        st.button(
            "後一場日 ▶",
            use_container_width=True,
            disabled=next_avail is None,
            on_click=_jump_to,
            args=(next_avail,) if next_avail else (),
        )
    with c_range:
        date_scope = st.selectbox("檢視範圍", options=["當日", "近 7 天"], index=0)
    with c_tier:
        tier_filter = st.selectbox(
            "燈號篩選",
            options=["ALL", TIER_GREEN, TIER_RED, TIER_YELLOW, TIER_NEUTRAL],
            format_func=lambda x: "全部燈號" if x == "ALL" else _tier_badge(x),
        )
    with c_sym:
        symbol_search = st.text_input("🔍 查個股歷季（如 ADI、CSCO）", value="").strip().upper()

    st.divider()

    # ==================== 決定左欄清單資料 ====================
    picked_iso = picked_date.isoformat()
    if symbol_search:
        calls_list = list(reversed(get_company_history(engine, symbol_search, limit=16)))
        if tier_filter != "ALL":
            calls_list = [r for r in calls_list if r["tier"] == tier_filter]
        list_title = f"🔍 `{symbol_search}` 歷史法說會（共 {len(calls_list)} 場）"
    else:
        if date_scope == "近 7 天":
            start_iso = (picked_date - timedelta(days=6)).isoformat()
            calls_list = _get_calls_in_date_range(engine, start_iso, picked_iso, tier=tier_filter)
            list_title = f"📅 {start_iso} ~ {picked_iso}（共 {len(calls_list)} 場）"
        else:
            calls_list = _get_calls_in_date_range(engine, picked_iso, picked_iso, tier=tier_filter)
            list_title = f"📅 {picked_iso} 法說會（共 {len(calls_list)} 場）"

    # 若目前選中場次不在清單內，自動選第一筆重點場次
    valid_ids = [r["event_id"] for r in calls_list]
    if valid_ids and st.session_state["selected_event_id"] not in valid_ids:
        st.session_state["selected_event_id"] = valid_ids[0]
    elif not valid_ids:
        st.session_state["selected_event_id"] = ""

    # ==================== 主體左右雙欄（Master–Detail） ====================
    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        st.markdown(f"#### {list_title}")

        if not calls_list:
            if symbol_search:
                st.info(f"查無 `{symbol_search}` 符合條件的法說會紀錄。")
            elif date_scope == "當日" and tier_filter == "ALL":
                st.warning(f"**{picked_iso} 當日無法說會**")
                if prev_avail:
                    st.button(
                        f"跳回最近有法說會日（{prev_avail}）",
                        on_click=_jump_to,
                        args=(prev_avail,),
                        use_container_width=True,
                    )
            else:
                st.info("此條件下無法說會紀錄，請調整日期或燈號篩選。")
        else:
            for row in calls_list:
                eid = row["event_id"]
                is_active = eid == st.session_state["selected_event_id"]
                emoji = _tier_emoji(row["tier"])
                co_short = (row.get("company_name") or row["symbol"])[:22]
                opt_delta = _fmt_num(row.get("opt_vs_trailing_4q_mean"), 1, signed=True)
                pr_str = _fmt_pr(row.get("pr_opt_vs_4q"))
                sub_tag = f"{row['call_date']} · " if (symbol_search or date_scope == "近 7 天") else ""
                btn_label = f"{emoji} {row['symbol']} · {co_short}\n{sub_tag}{row['year']} Q{row['quarter']}｜改善 {opt_delta} ({pr_str})"

                if st.button(
                    btn_label,
                    key=f"pick_{eid}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_event_id"] = eid
                    st.rerun()

    with right_col:
        active_id = st.session_state.get("selected_event_id") or ""
        active_row = get_call_by_id(engine, active_id) if active_id else None

        if active_row is None:
            st.markdown("### 👈 請從左側選擇日期或法說會")
            st.caption(
                "點選標準月曆日期（或使用上方「◀ 前一場日 / 後一場日 ▶」快速切換），"
                "即可在此處查看該場法說會的量化燈號、240 場 PR 值與繁中白話簡報。"
            )
        else:
            cached = get_plain_report(engine, active_id)
            _render_detail_panel(
                engine,
                active_row,
                cached["report"] if cached else None,
                from_cache=True,
                allow_generate_btn=True,
            )

    st.divider()
    st.caption(DISCLAIMER_ZH)


if __name__ == "__main__":
    main()
