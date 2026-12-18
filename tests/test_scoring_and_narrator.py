"""Phase 2 測試：Stage 1 評分／向量與 Stage 2 白話解讀 AI（全離線 Mock，零 API 費用）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import TIER_GREEN
from core.db import create_db_engine, init_db, upsert_call_scores
from core.narrator import (
    build_exact_trigger_reason,
    build_narrator_payload,
    generate_plain_report,
)
from core.scoring import (
    chunk_text_by_budget,
    embed_transcript_sections_sync,
    pool_and_normalize_vectors,
    validate_score_payload,
)


def test_validate_score_payload_enforces_strict_bounds() -> None:
    valid = {
        "prepared_optimism": 72,
        "qa_optimism": 65,
        "ambiguity_score": 41,
        "qa_evasiveness": 36,
        "guidance_revision": 1,
        "optimistic_quote": "Demand accelerated across all regions.",
        "evasive_quote": "We won't break out specifics today.",
        "brief_rationale": "Confident remarks with modest Q&A caution.",
    }
    assert validate_score_payload(valid)["prepared_optimism"] == 72

    for bad_key, bad_val in (
        ("prepared_optimism", 105),
        ("qa_optimism", -1),
        ("ambiguity_score", True),
        ("guidance_revision", 3),
    ):
        broken = dict(valid)
        broken[bad_key] = bad_val
        with pytest.raises(ValueError):
            validate_score_payload(broken)


def test_chunking_and_weighted_embedding_pooling() -> None:
    long_text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text_by_budget(long_text, max_words=50, max_chars=5000)
    assert len(chunks) == 3
    assert " ".join(chunks) == long_text  # 零截斷

    v1 = np.zeros(1536, dtype=np.float32)
    v2 = np.zeros(1536, dtype=np.float32)
    v1[0] = 1.0
    v2[1] = 1.0
    pooled = pool_and_normalize_vectors([v1, v2], [3.0, 1.0], expected_dim=1536)
    assert abs(float(np.linalg.norm(pooled)) - 1.0) < 1e-6
    assert pooled[0] > pooled[1]  # 權重較大者主導方向

    # 測試批次呼叫 embed_transcript_sections_sync
    class _FakeEmbedClient:
        def __init__(self) -> None:
            self.embeddings = self

        def create(self, model: str, input: list[str]):
            data = []
            for idx, _ in enumerate(input):
                vec = np.zeros(1536, dtype=np.float32)
                vec[idx % 10] = 1.0
                data.append(SimpleNamespace(index=idx, embedding=vec.tolist()))
            return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=250))

    res = embed_transcript_sections_sync("prepared sample text", "qa sample text", client=_FakeEmbedClient())
    assert res.prep_vec is not None and res.qa_vec is not None
    assert res.total_tokens == 250
    assert abs(float(np.linalg.norm(res.prep_vec)) - 1.0) < 1e-6


def test_narrator_payload_and_permanent_cache(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'narrator.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)

    prev_row = {
        "event_id": "NVDA_2025_Q1",
        "symbol": "NVDA",
        "company_name": "NVIDIA Corp",
        "gics_sector": "Information Technology",
        "year": 2025,
        "quarter": 1,
        "call_date": "2025-05-22",
        "source": "test",
        "model_snapshot": "gpt-4o-mini-2024-07-18",
        "prompt_version": "v2",
        "prepared_optimism": 68.0,
        "qa_optimism": 60.0,
        "optimism_score": 64.0,
        "qa_tone_drop": -8.0,
        "ambiguity_score": 45.0,
        "qa_evasiveness": 40.0,
        "guidance_revision": 0.0,
        "tier": "NEUTRAL",
        "brief_rationale": "Solid demand but cautious on near-term supply constraints.",
        "optimistic_quote_raw": "Data center demand remains healthy.",
        "evasive_quote_raw": "Supply timing is still fluid.",
    }
    curr_row = {
        "event_id": "NVDA_2025_Q2",
        "symbol": "NVDA",
        "company_name": "NVIDIA Corp",
        "gics_sector": "Information Technology",
        "year": 2025,
        "quarter": 2,
        "call_date": "2025-08-27",
        "source": "test",
        "model_snapshot": "gpt-4o-mini-2024-07-18",
        "prompt_version": "v2",
        "prepared_optimism": 78.0,
        "qa_optimism": 72.0,
        "optimism_score": 75.0,
        "qa_tone_drop": -6.0,
        "ambiguity_score": 38.0,
        "qa_evasiveness": 32.0,
        "guidance_revision": 2.0,
        "opt_vs_trailing_4q_mean": 9.5,
        "pr_opt_vs_4q": 94.0,
        "pr_ambiguity": 18.0,
        "pr_evasiveness": 20.0,
        "pr_window_n": 240,
        "tier": TIER_GREEN,
        "tier_flags_json": json.dumps(["TONE_INFLECTION_TOP20"]),
        "is_cold_start": False,
        "brief_rationale": "Strong beat-and-raise tone sustained in Q&A.",
        "optimistic_quote_raw": "Blackwell production is ramping faster than planned in 2025.",
        "evasive_quote_raw": "We are not guiding beyond next quarter margins.",
    }
    upsert_call_scores(engine, [prev_row, curr_row])

    payload = build_narrator_payload(curr_row, prev_row)
    assert payload["previous_quarter_context"]["event_id"] == "NVDA_2025_Q1"
    assert payload["verdict"]["tier"] == TIER_GREEN
    assert "Blackwell" in payload["current_evidence"]["bullish_quotes"][0]["text"]

    call_counter = {"n": 0}

    class _FakeNarratorClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            call_counter["n"] += 1
            fake_report = {
                "headline": "語氣顯著轉強且無閃躲紅燈，屬優先觀察候選",
                "score_breakdown": "本季較自身過去四季提升 +9.5 分（PR 94），模糊度與 Q&A 閃躲度皆處低檔。",
                "qoq_shift_analysis": "相較上季對供應鏈保守，本季明確轉向放量信心。",
                "bullish_signals": [
                    {
                        "quote_en": "Blackwell production is ramping faster than planned in 2025.",
                        "section": "PREPARED",
                        "explanation_zh": "明確指出新產品放量進度優於原訂規劃。",
                    }
                ],
                "warning_signals": [
                    {
                        "quote_en": "We are not guiding beyond next quarter margins.",
                        "section": "QA",
                        "explanation_zh": "對下季之後的毛利率保持保留態度。",
                    }
                ],
                "bottom_line_note": "法說會語氣轉強候選訊號明確，可納入研究觀察並留意毛利率能見度。",
            }
            return SimpleNamespace(
                model="gpt-4o-mini-2024-07-18",
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fake_report, ensure_ascii=False)))],
                usage=SimpleNamespace(total_tokens=620),
            )

    fake_cli = _FakeNarratorClient()
    rep1, cached1, tok1 = generate_plain_report(engine, "NVDA_2025_Q2", client=fake_cli, persist=True)
    rep2, cached2, tok2 = generate_plain_report(engine, "NVDA_2025_Q2", client=fake_cli, persist=True)

    assert cached1 is False and tok1 == 620
    assert cached2 is True and tok2 == 0
    assert call_counter["n"] == 1  # 第二次讀取 100% 命中快取，不重叫 API
    assert rep1["headline"] == rep2["headline"]


def test_exact_trigger_reason_prevents_dual_red_contradiction() -> None:
    """語氣雖回升但因高模糊+高閃躲亮紅燈時，觸發原因必須明示回升＋雙紅燈，禁止誤稱語氣轉弱。"""
    de_like_row = {
        "opt_vs_trailing_4q_mean": 15.375,
        "pr_opt_vs_4q": 100.0,
        "pr_ambiguity": 87.1,
        "pr_evasiveness": 91.3,
        "pr_prep_drift_4q": 51.3,
        "pr_qoq_prep_drift": 50.0,
    }
    reason = build_exact_trigger_reason(
        tier="RED_FLAG",
        flags=["HIGH_AMBIGUITY_P85", "HIGH_EVASIVENESS_P85", "TONE_INFLECTION_TOP20"],
        current_row=de_like_row,
    )
    assert "回升" in reason
    assert "高模糊度" in reason and "高閃躲度" in reason
    assert "切勿描述為語氣轉弱" in reason

    yellow_reason = build_exact_trigger_reason(
        tier="YELLOW_SHIFT",
        flags=["NARRATIVE_SHIFT_HIGH_P85"],
        current_row={
            "opt_vs_trailing_4q_mean": 1.2,
            "pr_opt_vs_4q": 53.3,
            "pr_ambiguity": 40.0,
            "pr_evasiveness": 35.0,
            "pr_prep_drift_4q": 99.6,
            "pr_qoq_prep_drift": 96.0,
        },
    )
    assert "PR 99.6" in yellow_reason and "敘事突變" in yellow_reason

    # 驗證彎引號＋前綴詞重複引文會被自動去重
    dedup_payload = build_narrator_payload(
        {
            "event_id": "MDT_2025_Q4",
            "symbol": "MDT",
            "year": 2025,
            "quarter": 4,
            "call_date": "2025-05-21",
            "tier": "YELLOW_SHIFT",
            "evasive_quote_raw": "It's highly likely that the impact from tariffs will change, and we'll keep you updated.",
            "extra_quotes_json": json.dumps(
                {
                    "bullish_quotes": [],
                    "warning_quotes": [
                        {
                            "section": "QA",
                            "speaker": "CFO",
                            "text": "All that said, it’s highly likely that the impact from tariffs will change, and we’ll keep you updated.",
                        }
                    ],
                }
            ),
        }
    )
    assert len(dedup_payload["current_evidence"]["warning_quotes"]) == 1

