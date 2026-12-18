"""Phase 2 測試：單筆法說會清洗、Prepared/Q&A 雙區塊切分與三層去識別化（core/clean.py）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from core.clean import clean_single_transcript


def _build_realistic_segments() -> list[dict[str, str]]:
    filler = (
        "We delivered strong operational execution across enterprise accounts and maintained disciplined "
        "cost management while expanding gross margins and generating resilient free cash flow across regions. "
    ) * 14  # > 250 words
    return [
        {"speaker": "Executives", "text": "Tim Cook - CEO; Luca Maestri - CFO"},
        {"speaker": "Analysts", "text": "Erik Woodring - Morgan Stanley"},
        {
            "speaker": "Tim Cook - CEO",
            "text": (
                f"Good afternoon everyone. Apple delivered record Q4 2025 revenue of $2025 million "
                f"with iPhone and Apple Watch momentum in fiscal year 2025. {filler}"
            ),
        },
        {
            "speaker": "Operator",
            "text": "We will now begin the question-and-answer session. Our first question comes from Erik Woodring.",
        },
        {
            "speaker": "Erik Woodring",
            "text": "Thank you, Tim. Can you comment on iPhone gross margins and 2026 visibility?",
        },
        {
            "speaker": "Tim Cook - CEO",
            "text": (
                "Thanks Erik. While we remain confident in Apple's long-term pipeline, we won't break out "
                "specific product-level margin targets beyond our formal guidance of $35 per unit."
            ),
        },
    ]


def test_clean_splits_prepared_and_qa_and_masks_entities_preserving_dollars() -> None:
    segs = _build_realistic_segments()
    res = clean_single_transcript(segs, symbol="AAPL", company_name="Apple Inc.")

    assert res.qa_split_method == "tier1_handoff_marker"
    assert res.prepared_word_count >= 200
    assert res.qa_word_count > 20

    # 原文保留真實公司、產品與人名
    assert "Apple" in res.prepared_raw
    assert "iPhone" in res.prepared_raw
    assert "Tim Cook" in res.prepared_raw

    # 去識別化版本遮蔽公司、產品、高管、分析師與年份季度
    assert "Apple" not in res.prepared_anon
    assert "iPhone" not in res.prepared_anon
    assert "Tim Cook" not in res.prepared_anon
    assert "Erik Woodring" not in res.qa_anon
    assert "[COMPANY]" in res.prepared_anon
    assert "[PRODUCT]" in res.prepared_anon
    assert "[EXECUTIVE]" in res.prepared_anon
    assert "[CURRENT_QUARTER]" in res.prepared_anon
    assert "[FISCAL_YEAR]" in res.prepared_anon

    # 金額數字 $2025 與 $35 絕不可被誤遮成 [YEAR]
    assert "$2025" in res.prepared_anon
    assert "$35" in res.qa_anon


def test_clean_rejects_empty_or_ultra_short_transcript() -> None:
    with pytest.raises(ValueError, match="不可為空"):
        clean_single_transcript([], symbol="AAPL")

    with pytest.raises(ValueError, match="過短"):
        clean_single_transcript(
            [{"speaker": "CEO", "text": "Hello everyone, good quarter."}],
            symbol="AAPL",
            allow_short=False,
        )
