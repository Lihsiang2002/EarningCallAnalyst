"""美股法說會語氣轉折與避雷雷達 V1 — Streamlit Public Beta 網頁介面。

三大核心頁籤：
1. 每日法說會雷達（Daily Screener）：依燈號、產業、代碼快速篩選近期候選與避雷標的。
2. 單場白話報告（Call Detail Card）：4 大核心指標卡 + 折疊全部原始分數 + 近 8 季趨勢圖 + 繁中白話原句解讀。
3. 即時貼上分析（Paste & Analyze）：貼上任意法說會文字即時跑分，內建字數、每日限額與 BYOK/管理員解鎖護欄。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import desc, func, select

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
    get_latest_calls,
    get_plain_report,
    init_db,
)
from core.narrator import build_exact_trigger_reason, generate_plain_report
from core.pipeline import process_single_call


DISCLAIMER_ZH = (
    "免責聲明：本平台提供美股法說會公開文本之 AI 量化語義與歷史統計分位分析，"
    "所有燈號、PR 值與白話摘要僅供研究資訊參考，不構成任何投資買賣建議或收益保證。"
)

TIER_ORDER = [TIER_GREEN, TIER_YELLOW, TIER_RED, TIER_NEUTRAL, TIER_COLD_START]


@st.cache_resource
def _get_engine():
    load_env()
    eng = create_db_engine()
    init_db(eng)
    return eng


def _tier_badge(tier: str) -> str:
    meta = TIER_META.get(tier, {})
    return f"{meta.get('emoji', '')} {meta.get('label_zh', tier)}"


def _fmt_num(val: Any, digits: int = 1, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(val))


def _fmt_pr(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "無歷史基準"
    return f"PR {float(val):.1f}"


def _render_report_card(call_row: Dict[str, Any], report: Optional[Dict[str, Any]], from_cache: bool = True) -> None:
    """統一渲染單場評分卡（主畫面 4 核心指標 + 折疊完整底層分數 + 繁中白話原句解讀）。"""
    tier = str(call_row.get("tier") or TIER_NEUTRAL)
    flags = json.loads(call_row.get("tier_flags_json") or "[]")
    exact_reason = build_exact_trigger_reason(tier, flags, call_row)

    title_co = call_row.get("company_name") or call_row.get("symbol")
    st.subheader(
        f"{_tier_badge(tier)} ｜ {call_row['symbol']} — {title_co} "
        f"({call_row['year']} Q{call_row['quarter']}｜{call_row['call_date']})"
    )
    st.caption(
        f"產業：{call_row.get('gics_sector') or '—'} ｜ 來源：{call_row.get('source') or '—'} ｜ "
        f"參考窗口：過去 {call_row.get('pr_window_n', 0)} 場"
    )

    if tier == TIER_GREEN:
        st.success(exact_reason)
    elif tier == TIER_RED:
        st.error(exact_reason)
    elif tier == TIER_YELLOW:
        st.warning(exact_reason)
    else:
        st.info(exact_reason)

    # 第一層：主畫面 4 張核心指標卡（一般投資人 10 秒看懂）
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "較近 4 季語氣改善",
        _fmt_num(call_row.get("opt_vs_trailing_4q_mean"), digits=2, signed=True),
        _fmt_pr(call_row.get("pr_opt_vs_4q")),
    )
    c2.metric(
        "回答模糊度（越低越透明）",
        _fmt_num(call_row.get("ambiguity_score"), digits=0),
        _fmt_pr(call_row.get("pr_ambiguity")),
        delta_color="inverse",
    )
    c3.metric(
        "Q&A 閃躲度（越低越直接）",
        _fmt_num(call_row.get("qa_evasiveness"), digits=0),
        _fmt_pr(call_row.get("pr_evasiveness")),
        delta_color="inverse",
    )
    c4.metric(
        "4 季敘事語義偏移",
        _fmt_num(call_row.get("prep_drift_vs_4q_centroid"), digits=3),
        _fmt_pr(call_row.get("pr_prep_drift_4q")),
    )

    # 第二層：折疊區完整公開所有底層原始分數（杜絕黑箱）
    with st.expander("🔍 展開完整量化細節（全部底層原始分數）"):
        detail_df = pd.DataFrame(
            [
                ("講稿樂觀度 (prepared_optimism)", _fmt_num(call_row.get("prepared_optimism"), 1)),
                ("問答樂觀度 (qa_optimism)", _fmt_num(call_row.get("qa_optimism"), 1)),
                ("綜合樂觀度 (optimism_score)", _fmt_num(call_row.get("optimism_score"), 1)),
                ("講稿→Q&A 語氣落差 (qa_tone_drop)", _fmt_num(call_row.get("qa_tone_drop"), 1, signed=True)),
                ("財測指引方向 (guidance_revision, -2~+2)", _fmt_num(call_row.get("guidance_revision"), 0, signed=True)),
                ("較上一季語氣變化 (qoq_opt_diff)", _fmt_num(call_row.get("qoq_opt_diff"), 2, signed=True)),
                ("跨季講稿偏移 (qoq_prep_drift)", f"{_fmt_num(call_row.get('qoq_prep_drift'), 4)} ({_fmt_pr(call_row.get('pr_qoq_prep_drift'))})"),
                ("跨年同季偏移 (yoy_prep_drift)", _fmt_num(call_row.get("yoy_prep_drift"), 4)),
                ("講稿 vs Q&A 語義背離", _fmt_num(call_row.get("prep_qa_divergence"), 4)),
                ("評分模型快照", f"{call_row.get('model_snapshot')} ({call_row.get('prompt_version')})"),
            ],
            columns=["指標", "數值"],
        )
        st.dataframe(detail_df, use_container_width=True, hide_index=True)

    # Stage 2 繁體中文白話簡報卡
    if report:
        cache_tag = "快取秒讀（0 費用）" if from_cache else "本次即時生成"
        st.markdown(f"### 📝 AI 白話研究簡報（{cache_tag}）")
        st.markdown(f"**一句話總評**：{report.get('headline', '')}")
        st.markdown(f"**為何獲得這個分數與燈號**：{report.get('score_breakdown', '')}")
        st.markdown(f"**與上一季相比的關鍵轉向**：{report.get('qoq_shift_analysis', '')}")

        col_b, col_w = st.columns(2)
        with col_b:
            st.markdown("#### 🟢 正向／候選訊號原句")
            for item in report.get("bullish_signals") or []:
                st.markdown(f"> *\"{item.get('quote_en', '')}\"*  \n> `[{item.get('section', '')}]` {item.get('explanation_zh', '')}")
        with col_w:
            st.markdown("#### 🔴 警戒／留意訊號原句")
            for item in report.get("warning_signals") or []:
                st.markdown(f"> *\"{item.get('quote_en', '')}\"*  \n> `[{item.get('section', '')}]` {item.get('explanation_zh', '')}")

        st.info(f"**觀察結論**：{report.get('bottom_line_note', '')}")
    else:
        st.markdown("### 📌 還原後關鍵英文原句（尚未生成中文白話快取）")
        col_b, col_w = st.columns(2)
        with col_b:
            st.markdown("**🟢 看多承諾句**")
            st.markdown(f"> *\"{call_row.get('optimistic_quote_raw') or call_row.get('optimistic_quote_anon') or '—'}\"*")
        with col_w:
            st.markdown("**🔴 警戒／閃躲句**")
            st.markdown(f"> *\"{call_row.get('evasive_quote_raw') or call_row.get('evasive_quote_anon') or '—'}\"*")
        if call_row.get("brief_rationale"):
            st.caption(f"Stage 1 英文摘要：{call_row['brief_rationale']}")


def _render_company_trend_chart(history_rows: List[Dict[str, Any]], symbol: str) -> None:
    """繪製單一公司近 8 季 Prepared / Q&A / 綜合樂觀度走勢折線圖。"""
    if len(history_rows) < 2:
        return
    labels = [f"{r['year']} Q{r['quarter']}" for r in history_rows]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["prepared_optimism"] for r in history_rows],
            mode="lines+markers",
            name="講稿樂觀度 (Prepared)",
            line={"color": "#2563eb", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["qa_optimism"] for r in history_rows],
            mode="lines+markers",
            name="問答樂觀度 (Q&A)",
            line={"color": "#f59e0b", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[r["optimism_score"] for r in history_rows],
            mode="lines+markers",
            name="綜合樂觀度",
            line={"color": "#10b981", "width": 3, "dash": "dot"},
            customdata=[_tier_badge(str(r.get("tier"))) for r in history_rows],
            hovertemplate="%{x}<br>綜合樂觀: %{y:.1f}<br>燈號: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{symbol} 近 {len(history_rows)} 季法說會語氣走勢",
        yaxis_title="樂觀分數 (0–100)",
        height=310,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(fig, use_container_width=True)


def _get_distinct_sectors(engine) -> List[str]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(call_scores_table.c.gics_sector)
            .where(call_scores_table.c.gics_sector.is_not(None))
            .distinct()
            .order_by(call_scores_table.c.gics_sector)
        ).all()
    return [str(r[0]) for r in rows if r[0]]


def _get_latest_date(engine) -> str:
    with engine.connect() as conn:
        val = conn.execute(select(func.max(call_scores_table.c.call_date))).scalar_one()
    return str(val or "—")


def main() -> None:
    st.set_page_config(
        page_title="EarningCallAnalyst｜美股法說會語氣轉折與避雷雷達",
        page_icon="📡",
        layout="wide",
    )

    engine = _get_engine()
    counts = count_table_rows(engine)
    latest_dt = _get_latest_date(engine)

    # Session 狀態：跨頁籤記憶目前選中的場次與匿名訪客 ID
    if "selected_event_id" not in st.session_state:
        top1 = get_latest_calls(engine, limit=1)
        st.session_state["selected_event_id"] = top1[0]["event_id"] if top1 else ""
    if "client_id" not in st.session_state:
        st.session_state["client_id"] = hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:16]

    # 側邊欄摘要與快速查公司
    with st.sidebar:
        st.title("📡 EarningCallAnalyst")
        st.caption("美股法說會語氣轉折與避雷雷達 V1")
        st.metric("已收錄法說會", f"{counts['call_scores']:,} 場")
        st.metric("最新收錄日期", latest_dt)
        st.metric("已快取白話報告", f"{counts['plain_reports']:,} 份")
        st.divider()
        st.markdown(
            "**四級燈號說明（近 240 場嚴格因果）**\n"
            "- 🟢 優先候選：近 4 季改善 `>= P80` 且無雙紅燈\n"
            "- 🟡 敘事突變：4 季/跨季語義偏移 `>= P85`\n"
            "- 🔴 警戒避雷：近 4 季惡化 `<= P20` 或模糊＋閃躲雙 `>= P85`\n"
            "- ⚪ 常態中性：無顯著轉折或異常"
        )

    tab_radar, tab_detail, tab_paste = st.tabs(
        ["📡 每日法說會雷達", "📄 單場白話報告", "🧪 即時貼上分析"]
    )

    # ==================== Tab 1：每日法說會雷達 ====================
    with tab_radar:
        st.header("📡 美股法說會語氣雷達（Daily Screener）")

        recent_240 = get_latest_calls(engine, limit=240)
        tier_cnts = pd.Series([r["tier"] for r in recent_240]).value_counts().to_dict() if recent_240 else {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("近 240 場 🟢 優先候選", f"{tier_cnts.get(TIER_GREEN, 0)} 場")
        m2.metric("近 240 場 🟡 敘事突變", f"{tier_cnts.get(TIER_YELLOW, 0)} 場")
        m3.metric("近 240 場 🔴 警戒避雷", f"{tier_cnts.get(TIER_RED, 0)} 場")
        m4.metric("近 240 場 ⚪ 常態中性", f"{tier_cnts.get(TIER_NEUTRAL, 0)} 場")

        f1, f2, f3, f4 = st.columns([2, 2, 1.5, 1])
        tier_filter = f1.selectbox(
            "篩選燈號",
            options=["ALL"] + TIER_ORDER,
            format_func=lambda x: "全部燈號" if x == "ALL" else _tier_badge(x),
        )
        sector_filter = f2.selectbox("篩選產業", options=["ALL"] + _get_distinct_sectors(engine), format_func=lambda x: "全部產業" if x == "ALL" else x)
        symbol_filter = f3.text_input("搜尋代碼（如 NVDA、ADI）", value="").strip().upper()
        limit_n = f4.selectbox("顯示筆數", options=[50, 100, 240], index=0)

        rows = get_latest_calls(
            engine,
            limit=limit_n,
            tier=None if tier_filter == "ALL" else tier_filter,
            symbol=symbol_filter or None,
            sector=None if sector_filter == "ALL" else sector_filter,
        )

        if not rows:
            st.warning("查無符合條件的法說會紀錄，請調整篩選條件。")
        else:
            df_show = pd.DataFrame(
                [
                    {
                        "場次 ID": r["event_id"],
                        "代碼": r["symbol"],
                        "公司": r.get("company_name") or r["symbol"],
                        "日期": r["call_date"],
                        "燈號": _tier_badge(r["tier"]),
                        "樂觀度": round(float(r["optimism_score"]), 1),
                        "較近 4 季改善": None if r["opt_vs_trailing_4q_mean"] is None else round(float(r["opt_vs_trailing_4q_mean"]), 2),
                        "改善 PR": r["pr_opt_vs_4q"],
                        "模糊 PR": r["pr_ambiguity"],
                        "閃躲 PR": r["pr_evasiveness"],
                        "敘事偏移 PR": r["pr_prep_drift_4q"],
                    }
                    for r in rows
                ]
            )
            st.dataframe(df_show, use_container_width=True, hide_index=True, height=420)

            pick_id = st.selectbox(
                "選擇場次（選好後切換至「📄 單場白話報告」頁籤查看完整分析）",
                options=[r["event_id"] for r in rows],
                format_func=lambda eid: next(
                    f"{_tier_badge(r['tier'])} {r['event_id']} ({r['call_date']}) — {r.get('company_name') or r['symbol']}"
                    for r in rows
                    if r["event_id"] == eid
                ),
            )
            if pick_id:
                st.session_state["selected_event_id"] = pick_id

    # ==================== Tab 2：單場白話報告 ====================
    with tab_detail:
        st.header("📄 單場白話研究報告")

        d1, d2 = st.columns([1.5, 2.5])
        sym_input = d1.text_input(
            "直接輸入代碼查歷史場次（選填，如 CSCO / DE / ADI）",
            value="",
            key="detail_sym_search",
        ).strip().upper()

        if sym_input:
            comp_hist = get_company_history(engine, sym_input, limit=12)
            comp_hist_desc = list(reversed(comp_hist))
            if comp_hist_desc:
                chosen_id = d2.selectbox(
                    f"選擇 {sym_input} 歷史場次",
                    options=[r["event_id"] for r in comp_hist_desc],
                    format_func=lambda eid: next(
                        f"{_tier_badge(r['tier'])} {r['event_id']} ({r['call_date']})"
                        for r in comp_hist_desc
                        if r["event_id"] == eid
                    ),
                )
                st.session_state["selected_event_id"] = chosen_id
            else:
                d2.warning(f"資料庫尚無 {sym_input} 的歷史場次。")

        active_id = st.session_state.get("selected_event_id") or ""
        active_row = get_call_by_id(engine, active_id) if active_id else None

        if active_row is None:
            st.info("請先於左側雷達或上方搜尋列選擇一場法說會。")
        else:
            cached_rep = get_plain_report(engine, active_id)
            report_dict = cached_rep["report"] if cached_rep else None

            _render_report_card(active_row, report_dict, from_cache=True)

            if report_dict is None:
                if st.button("✨ 立即生成此場繁中白話報告（存入永久快取，約台幣 0.02 元）", type="primary"):
                    with st.spinner("正在呼叫 Stage 2 白話解讀 AI（只讀結構化 JSON）..."):
                        try:
                            new_rep, _, tok = generate_plain_report(engine, active_id, persist=True)
                            st.success(f"已生成並寫入永久快取（耗用 {tok:,} tokens）！")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"生成失敗：{exc}")

            hist_8 = get_company_history(engine, active_row["symbol"], limit=8)
            _render_company_trend_chart(hist_8, active_row["symbol"])

    # ==================== Tab 3：即時貼上分析 ====================
    with tab_paste:
        st.header("🧪 即時貼上任意法說會逐字稿分析")
        st.caption(
            f"貼上任一美股法說會逐字稿（{GUARDRAILS.min_paste_chars:,}–{GUARDRAILS.max_paste_chars:,} 字元），"
            "即時對照本庫過去 240 場因果門檻產出燈號與繁中白話報告。"
        )

        with st.expander("🔑 自帶 OpenAI API Key（BYOK）或管理員解鎖（選填）"):
            byok_key = st.text_input("你的 OpenAI API Key（不佔站方免費額度，不儲存）", type="password").strip()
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
                "貼上法說會逐字稿原文（支援含講者名或純文字段落）*",
                height=260,
                placeholder="Tim Cook - CEO: Good afternoon everyone...\nOperator: We will now begin the question-and-answer session...",
            )
            persist_opt = st.checkbox("同時寫入正式資料庫（僅管理員可用）", value=False, disabled=not is_admin)
            submitted = st.form_submit_button("🚀 開始即時評分與白話解讀", type="primary")

        if submitted:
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
            else:
                # 若未提供 BYOK 且非管理員，執行每日個人／全站防刷限額檢核
                allowed = True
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
                    else:
                        st.caption(f"今日免費額度使用：{used_c}/{c_lim}（全站 {used_s}/{s_lim}）")

                if allowed:
                    with st.spinner("正在執行雙軌清洗、Stage 1 評分與向量、240 場因果評級與 Stage 2 白話報告..."):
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
                                f"分析完成！模式：{'已寫入正式庫' if res.persisted else '安全試算（未寫入資料庫）'} ｜ "
                                f"總耗用 {sum(res.tokens_used.values()):,} tokens"
                            )
                            _render_report_card(res.call_score, res.plain_report, from_cache=res.report_from_cache)
                        except Exception as exc:
                            st.error(f"分析過程發生錯誤：{exc}")

    st.divider()
    st.caption(DISCLAIMER_ZH)


if __name__ == "__main__":
    main()
