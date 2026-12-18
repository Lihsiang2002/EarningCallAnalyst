"""Phase 2 端到端管線測試：既有公司、冷啟動新公司、冪等防重、persist=False 試算模式（零 API 費用）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import TIER_COLD_START, TIER_GREEN
from core.db import (
    count_table_rows,
    create_db_engine,
    init_db,
    pack_vector_f16,
    upsert_call_scores,
    upsert_embeddings,
)
from core.pipeline import IncomingCall, process_single_call


class _MockOpenAIClient:
    """離線模擬 OpenAI Chat + Embeddings 客戶端，並精確記錄各階段呼叫次數。"""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)
        self.embeddings = SimpleNamespace(create=self._create_embeddings)
        self.calls = {"score": 0, "extra_quotes": 0, "narrator": 0, "embed": 0}

    def create(self, **kwargs):
        schema_name = kwargs["response_format"]["json_schema"]["name"]
        if schema_name == "earnings_call_sentiment_v2":
            self.calls["score"] += 1
            body = {
                "prepared_optimism": 82,
                "qa_optimism": 76,
                "ambiguity_score": 34,
                "qa_evasiveness": 30,
                "guidance_revision": 2,
                "optimistic_quote": "[COMPANY] expects accelerating demand for [PRODUCT] through [YEAR].",
                "evasive_quote": "We will share more granularity on pricing next quarter.",
                "brief_rationale": "Strong broad-based momentum with transparent Q&A responses.",
            }
            return SimpleNamespace(
                model="gpt-4o-mini-2024-07-18",
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body)))],
                usage=SimpleNamespace(prompt_tokens=800, completion_tokens=120, total_tokens=920),
            )
        if schema_name == "earnings_call_extra_quotes_v1":
            self.calls["extra_quotes"] += 1
            body = {
                "bullish_quotes": [
                    {
                        "section": "PREPARED",
                        "speaker": "Tim Cook",
                        "text": "Apple expects accelerating demand for iPhone through 2026.",
                        "reason_zh": "明確看好旗艦產品延續至明年的加速動能。",
                    }
                ],
                "warning_quotes": [
                    {
                        "section": "QA",
                        "speaker": "Tim Cook",
                        "text": "We will share more granularity on pricing next quarter.",
                        "reason_zh": "對定價細節暫時保留至下季說明。",
                    }
                ],
            }
            return SimpleNamespace(
                model="gpt-4o-mini-2024-07-18",
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body, ensure_ascii=False)))],
                usage=SimpleNamespace(total_tokens=450),
            )
        if schema_name == "earnings_plain_report_v1":
            self.calls["narrator"] += 1
            body = {
                "headline": "語氣大幅轉強且透明度佳，列為優先觀察候選",
                "score_breakdown": "本季綜合樂觀度達 79 分，顯著高於過去四季平均。",
                "qoq_shift_analysis": "相較上季語氣更積極，且敘事焦點明確。",
                "bullish_signals": [
                    {
                        "quote_en": "Apple expects accelerating demand for iPhone through 2026.",
                        "section": "PREPARED",
                        "explanation_zh": "直接表態核心產品需求加速。",
                    }
                ],
                "warning_signals": [
                    {
                        "quote_en": "We will share more granularity on pricing next quarter.",
                        "section": "QA",
                        "explanation_zh": "定價策略仍留待下季補充。",
                    }
                ],
                "bottom_line_note": "屬正面語氣轉折訊號，僅供研究參考，非投資建議。",
            }
            return SimpleNamespace(
                model="gpt-4o-mini-2024-07-18",
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(body, ensure_ascii=False)))],
                usage=SimpleNamespace(total_tokens=500),
            )
        raise AssertionError(f"未預期的 schema_name: {schema_name}")

    def _create_embeddings(self, model: str, input: list[str]):
        self.calls["embed"] += 1
        data = []
        for idx, _ in enumerate(input):
            v = np.zeros(1536, dtype=np.float32)
            v[0] = 0.8
            v[(idx + 1) % 20] = 0.6
            v = v / np.linalg.norm(v)
            data.append(SimpleNamespace(index=idx, embedding=v.tolist()))
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=300))


def _seed_db_with_history(db_path: Path):
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)

    rng = np.random.default_rng(42)
    rows = []
    emb_rows = []
    base_vec = np.zeros(1536, dtype=np.float32)
    base_vec[0] = 1.0

    # 建立 50 場背景市場歷史（2025-01 ~ 2025-03）作為 240 場因果分位參考窗口
    for i in range(50):
        eid = f"MKT{i:02d}_2025_Q1"
        cdate = f"2025-02-{(i % 28) + 1:02d}"
        rows.append(
            {
                "event_id": eid,
                "symbol": f"MKT{i:02d}",
                "company_name": f"Market Co {i}",
                "gics_sector": "Industrials",
                "year": 2025,
                "quarter": 1,
                "call_date": cdate,
                "source": "seed",
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "prompt_version": "v2",
                "prepared_optimism": 65.0,
                "qa_optimism": 59.0,
                "optimism_score": 62.0,
                "qa_tone_drop": -6.0,
                "ambiguity_score": float(rng.integers(40, 56)),
                "qa_evasiveness": float(rng.integers(36, 52)),
                "guidance_revision": 0.0,
                "opt_vs_trailing_4q_mean": float(rng.normal(0.0, 4.0)),
                "prep_drift_vs_4q_centroid": float(rng.uniform(0.03, 0.12)),
                "qoq_prep_drift": float(rng.uniform(0.03, 0.13)),
                "tier": "NEUTRAL",
            }
        )

    # 建立 AAPL 過去 4 季歷史（均值 63.0，新季報 79.0 將大幅跳升 +16.0 -> 穩進 Top 20% 綠燈）
    for q_idx, (yr, qtr, dt, opt) in enumerate(
        [
            (2024, 1, "2024-05-02", 62.0),
            (2024, 2, "2024-08-01", 63.0),
            (2024, 3, "2024-11-01", 64.0),
            (2024, 4, "2025-01-31", 63.0),
        ]
    ):
        eid = f"AAPL_{yr}_Q{qtr}"
        rows.append(
            {
                "event_id": eid,
                "symbol": "AAPL",
                "company_name": "Apple Inc.",
                "gics_sector": "Information Technology",
                "year": yr,
                "quarter": qtr,
                "call_date": dt,
                "source": "seed",
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "prompt_version": "v2",
                "prepared_optimism": opt + 4.0,
                "qa_optimism": opt - 4.0,
                "optimism_score": opt,
                "qa_tone_drop": -8.0,
                "ambiguity_score": 44.0,
                "qa_evasiveness": 38.0,
                "guidance_revision": 0.0,
                "opt_vs_trailing_4q_mean": 0.5,
                "tier": "NEUTRAL",
                "brief_rationale": "Steady execution in prior quarter.",
                "optimistic_quote_raw": "Services reached a new record.",
                "evasive_quote_raw": "Macro headwinds remain uncertain.",
            }
        )
        emb_rows.append(
            {
                "event_id": eid,
                "symbol": "AAPL",
                "call_date": dt,
                "embed_model": "text-embedding-3-small",
                "dim": 1536,
                "prep_vec_f16": pack_vector_f16(base_vec),
                "qa_vec_f16": pack_vector_f16(base_vec),
            }
        )

    upsert_call_scores(engine, rows)
    upsert_embeddings(engine, emb_rows)
    return engine


def _sample_incoming_call(event_id: str, symbol: str, company: str, call_date: str) -> IncomingCall:
    filler = (
        "We achieved strong growth across enterprise deployments and expanded recurring cash flows "
        "while maintaining strict capital discipline and delivering solid product innovation globally. "
    ) * 14
    return IncomingCall(
        event_id=event_id,
        symbol=symbol,
        company_name=company,
        year=2025,
        quarter=2,
        call_date=call_date,
        structured_content=[
            {
                "speaker": "Tim Cook - CEO",
                "text": (
                    f"Good afternoon. {company} expects accelerating demand for iPhone through 2026. {filler}"
                ),
            },
            {
                "speaker": "Operator",
                "text": "We will now begin the question-and-answer session.",
            },
            {
                "speaker": "Analyst",
                "text": "Can you share pricing expectations?",
            },
            {
                "speaker": "Tim Cook - CEO",
                "text": "We will share more granularity on pricing next quarter.",
            },
        ],
        source="unit_test_e2e",
    )


def test_e2e_existing_company_green_idempotency_and_quote_restoration(tmp_path: Path) -> None:
    engine = _seed_db_with_history(tmp_path / "e2e.db")
    mock_cli = _MockOpenAIClient()

    incoming = _sample_incoming_call("AAPL_2025_Q2", "AAPL", "Apple Inc.", "2025-05-02")
    res1 = process_single_call(engine, incoming, client=mock_cli, persist=True)

    assert res1.skipped_existing is False
    assert res1.persisted is True
    assert res1.call_score["tier"] == TIER_GREEN
    assert res1.call_score["is_cold_start"] is False
    assert abs(res1.call_score["opt_vs_trailing_4q_mean"] - 16.0) < 1e-4
    # 原文引文已還原真實公司名與產品名
    assert "Apple" in res1.call_score["optimistic_quote_raw"]
    assert "iPhone" in res1.call_score["optimistic_quote_raw"]
    assert res1.call_score["extra_quotes_json"] is not None
    assert res1.plain_report is not None and res1.report_from_cache is False
    assert mock_cli.calls == {"score": 1, "extra_quotes": 1, "narrator": 1, "embed": 1}

    # 第二次呼叫同 event_id：冪等跳過，所有 API 呼叫次數皆不增加！
    res2 = process_single_call(engine, incoming, client=mock_cli, persist=True)
    assert res2.skipped_existing is True
    assert res2.report_from_cache is True
    assert mock_cli.calls == {"score": 1, "extra_quotes": 1, "narrator": 1, "embed": 1}


def test_e2e_cold_start_and_non_persistent_sandbox_mode(tmp_path: Path) -> None:
    engine = _seed_db_with_history(tmp_path / "e2e_cold.db")
    before_counts = count_table_rows(engine)
    mock_cli = _MockOpenAIClient()

    # 新公司 NEWCO 在 persist=False 試算模式跑完整流程
    incoming = _sample_incoming_call("NEWCO_2025_Q2", "NEWCO", "NewCo Corp", "2025-05-05")
    res = process_single_call(engine, incoming, client=mock_cli, persist=False)

    assert res.persisted is False
    assert res.call_score["is_cold_start"] is True
    assert res.call_score["tier"] == TIER_COLD_START  # 冷啟動絕不誤亮綠燈
    assert res.plain_report is not None
    # 資料庫筆數完全不受影響（不寫髒正式庫）
    assert count_table_rows(engine) == before_counts
