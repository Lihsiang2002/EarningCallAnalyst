"""Phase 4 測試：日期導向左右雙欄 Streamlit 介面無頭驗收（零 OpenAI API 費用）。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import DEFAULT_SQLITE_PATH


@pytest.mark.skipif(not DEFAULT_SQLITE_PATH.exists(), reason="尚未建立本機 radar.db")
def test_calendar_master_detail_defaults_to_latest_date_and_handles_empty_day() -> None:
    """驗證預設停在最新有法說會日、左點右看正常、且選到無場次日期明確提示「當日無法說會」。"""
    at = AppTest.from_file(str(_APP_ROOT / "ui" / "app.py"), default_timeout=20)
    at.run()

    assert not at.exception, f"Streamlit 啟動發生例外：{[e.value for e in at.exception]}"
    # 1. 預設自動停在最新有法說會日（2025-05-22，包含 ADI_2025_Q2 與 INTU_2025_Q3）
    assert at.date_input[0].value >= date(2025, 5, 16)
    assert any("不構成任何投資買賣建議" in c.value for c in at.caption)
    # 2. 預設即展開最新一場（優先綠燈 ADI_2025_Q2）之快取繁中白話報告，不需額外切換頁籤
    all_md = "\n".join(m.value for m in at.markdown)
    assert "白話研究簡報" in all_md or "還原後關鍵英文原句" in all_md

    # 3. 切到週末空日期（2025-05-18 週日）-> 必須明確顯示「當日無法說會」
    at.date_input[0].set_value(date(2025, 5, 18)).run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("當日無法說會" in w for w in warnings)

    # 4. 搜尋個股（CSCO）-> 左欄顯示 CSCO 歷史法說會清單
    at.text_input[0].set_value("CSCO").run()
    assert not at.exception
    all_md_csco = "\n".join(m.value for m in at.markdown)
    assert "CSCO" in all_md_csco
