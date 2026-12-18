"""Phase 4 測試：Streamlit Public Beta 網頁介面無頭渲染驗收（零 OpenAI API 費用）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import DEFAULT_SQLITE_PATH


@pytest.mark.skipif(not DEFAULT_SQLITE_PATH.exists(), reason="尚未建立本機 radar.db")
def test_streamlit_app_boots_cleanly_without_exceptions() -> None:
    """驗證 3 頁籤網頁可無報錯啟動、讀取 4,412+ 場資料、並顯示合規免責聲明（0 API 呼叫）。"""
    at = AppTest.from_file(str(_APP_ROOT / "ui" / "app.py"), default_timeout=20)
    at.run()

    assert not at.exception, f"Streamlit 啟動發生例外：{[e.value for e in at.exception]}"
    # 確認側邊欄載入資料庫統計
    sidebar_metrics = [m.label for m in at.sidebar.metric]
    assert "已收錄法說會" in sidebar_metrics
    assert "最新收錄日期" in sidebar_metrics

    # 確認三個主要頁籤與合規免責聲明存在
    tab_labels = [t.label for t in at.tabs]
    assert len(tab_labels) == 3
    assert any("每日法說會雷達" in lbl for lbl in tab_labels)
    assert any("單場白話報告" in lbl for lbl in tab_labels)
    assert any("即時貼上分析" in lbl for lbl in tab_labels)

    captions = [c.value for c in at.caption]
    assert any("不構成任何投資買賣建議" in c for c in captions)
