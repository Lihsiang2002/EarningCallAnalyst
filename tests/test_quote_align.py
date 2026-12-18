"""Phase 1 測試：去識別化引文還原模組（core/quote_align.py）。"""

from __future__ import annotations

import sys
from pathlib import Path

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from core.quote_align import align_call_quotes, align_quote_to_raw, has_placeholders


def test_regex_anchor_restores_placeholders_verbatim() -> None:
    prep_raw = (
        "CEO: Good afternoon everyone. "
        "We've continued to strengthen our industry-leading portfolio and increased production "
        "from our high-return assets in Guyana and the Permian. "
        "Our ongoing transformation is driving lower break evens with firm plans to improve them to $35 per barrel by 2027."
    )
    qa_raw = (
        "Analyst: Can you quantify Q4 gross margin?\n"
        "CFO: It's not a black and white answer, unfortunately for you, but you should have confidence."
    )

    opt_anon = (
        "We've continued to strengthen our industry-leading portfolio and increased production "
        "from our high-return assets in [PRODUCT] and the [PRODUCT]."
    )
    evas_anon = (
        "It's not a black and white answer, unfortunately for you, but you should have confidence."
    )

    opt_res, evas_res = align_call_quotes(opt_anon, evas_anon, prep_raw, qa_raw)
    assert opt_res.aligned is True
    assert opt_res.method == "regex_anchor"
    assert not has_placeholders(opt_res.raw_quote)
    assert "Guyana" in opt_res.raw_quote and "Permian" in opt_res.raw_quote
    assert opt_res.section == "PREPARED"

    assert evas_res.aligned is True
    assert evas_res.section == "QA"


def test_fuzzy_fallback_handles_minor_edits() -> None:
    prep_raw = (
        "In the second quarter, Microsoft delivered cloud revenue growth of 24 percent across Azure workloads. "
        "Demand remains exceptionally strong across enterprise customers."
    )
    # 模擬 LLM 略微改動標點與多出佔位符
    anon_quote = "In [CURRENT_QUARTER], [COMPANY] delivered cloud revenue growth of 24 percent across [PRODUCT] workloads!"
    res = align_quote_to_raw(anon_quote, prepared_raw=prep_raw, qa_raw="", prefer_section="PREPARED")
    assert res.aligned is True
    assert not has_placeholders(res.raw_quote)
    assert "Microsoft" in res.raw_quote and "Azure" in res.raw_quote


def test_empty_and_unmatched_graceful_fallback() -> None:
    empty_res = align_quote_to_raw("", prepared_raw="Some text.", qa_raw="")
    assert empty_res.aligned is False
    assert empty_res.raw_quote == ""

    unmatched_res = align_quote_to_raw(
        "This completely fabricated sentence never appeared anywhere in the call.",
        prepared_raw="We reported steady revenue growth in North America.",
        qa_raw="Thank you for the question on capital expenditure.",
    )
    assert unmatched_res.aligned is False
    assert "fabricated sentence" in unmatched_res.raw_quote
