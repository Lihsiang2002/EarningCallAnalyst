"""Phase 1 測試：資料庫雙後端、零未來洩漏因果評級與 4,412 場遷移黃金一致性驗證。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from config.settings import (
    DEFAULT_SQLITE_PATH,
    LEGACY_EMBED_DRIFT_PATH,
    LEGACY_LLM_FEATURES_PATH,
    TIER_COLD_START,
    TIER_GREEN,
    TIER_RED,
)
from core.db import (
    check_and_increment_usage,
    count_table_rows,
    create_db_engine,
    get_company_embeddings,
    get_company_history,
    get_latest_calls,
    get_plain_report,
    init_db,
    pack_vector_f16,
    save_plain_report,
    unpack_vector_f16,
    upsert_call_scores,
)
from core.ranking import (
    backfill_historical_rankings,
    compute_company_deltas,
    compute_embedding_drifts,
    evaluate_causal_ranking,
)


def _make_synthetic_window(n: int = 60) -> list[dict]:
    rng = np.random.default_rng(42)
    return [
        {
            "event_id": f"SYM_{i}",
            "call_date": f"2024-01-{(i % 28) + 1:02d}",
            "opt_vs_trailing_4q_mean": float(rng.normal(0.0, 5.0)),
            "ambiguity_score": float(rng.integers(35, 55)),
            "qa_evasiveness": float(rng.integers(30, 50)),
            "prep_drift_vs_4q_centroid": float(rng.uniform(0.03, 0.12)),
            "qoq_prep_drift": float(rng.uniform(0.03, 0.14)),
        }
        for i in range(n)
    ]


def test_cold_start_never_gets_false_green_and_flags_dual_red() -> None:
    window = _make_synthetic_window(80)

    # 新標的無前季歷史、常態模糊度 -> COLD_START（不可給綠燈）
    cold_normal = evaluate_causal_ranking(
        {
            "opt_vs_trailing_4q_mean": None,
            "ambiguity_score": 42.0,
            "qa_evasiveness": 35.0,
            "prep_drift_vs_4q_centroid": None,
            "qoq_prep_drift": None,
        },
        window,
    )
    assert cold_normal.is_cold_start is True
    assert cold_normal.tier == TIER_COLD_START

    # 新標的同時觸發高模糊與高閃躲 -> RED_FLAG
    cold_red = evaluate_causal_ranking(
        {
            "opt_vs_trailing_4q_mean": None,
            "ambiguity_score": 72.0,
            "qa_evasiveness": 68.0,
            "prep_drift_vs_4q_centroid": None,
            "qoq_prep_drift": None,
        },
        window,
    )
    assert cold_red.is_cold_start is True
    assert cold_red.tier == TIER_RED


def test_zero_future_leakage_in_backfill() -> None:
    """修改未來日期之極端值絕不可影響較早日期的 PR 與燈號。"""
    rng = np.random.default_rng(7)
    n = 90
    dates = pd.date_range("2024-01-02", periods=n, freq="D").strftime("%Y-%m-%d").tolist()
    base = pd.DataFrame(
        {
            "event_id": [f"E_{i:03d}" for i in range(n)],
            "call_date": dates,
            "opt_vs_trailing_4q_mean": rng.normal(0.0, 5.0, size=n),
            "ambiguity_score": rng.integers(35, 55, size=n).astype(float),
            "qa_evasiveness": rng.integers(30, 50, size=n).astype(float),
            "prep_drift_vs_4q_centroid": rng.uniform(0.03, 0.12, size=n),
            "qoq_prep_drift": rng.uniform(0.03, 0.14, size=n),
        }
    )

    perturbed = base.copy()
    # 把最後 20 天的未來紀錄改成極端離群值
    perturbed.loc[70:, "opt_vs_trailing_4q_mean"] = 999.0
    perturbed.loc[70:, "ambiguity_score"] = 99.0

    r1 = backfill_historical_rankings(base)
    r2 = backfill_historical_rankings(perturbed)

    # 第 0..69 天（嚴格早於被擾動日）結果必須完全一致
    pd.testing.assert_series_equal(r1.loc[:69, "pr_opt_vs_4q"], r2.loc[:69, "pr_opt_vs_4q"])
    pd.testing.assert_series_equal(r1.loc[:69, "tier"], r2.loc[:69, "tier"])


def test_vector_f16_roundtrip_and_usage_limits(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    v = rng.normal(size=1536).astype(np.float32)
    v = v / np.linalg.norm(v)
    blob = pack_vector_f16(v)
    assert blob is not None and len(blob) == 1536 * 2
    v_back = unpack_vector_f16(blob, expected_dim=1536)
    assert v_back is not None
    cos_sim = float(np.dot(v, v_back))
    assert cos_sim > 0.9999

    db_url = f"sqlite:///{(tmp_path / 'unit.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)

    # 測試貼上分析限額（個人 2 次、全站 3 次）
    ok1, _, c1, s1 = check_and_increment_usage(engine, "userA", "2026-12-18", client_limit=2, site_limit=3)
    ok2, _, c2, s2 = check_and_increment_usage(engine, "userA", "2026-12-18", client_limit=2, site_limit=3)
    ok3, msg3, c3, s3 = check_and_increment_usage(engine, "userA", "2026-12-18", client_limit=2, site_limit=3)
    ok4, _, c4, s4 = check_and_increment_usage(engine, "userB", "2026-12-18", client_limit=2, site_limit=3)
    ok5, msg5, _, _ = check_and_increment_usage(engine, "userC", "2026-12-18", client_limit=2, site_limit=3)

    assert (ok1, c1, s1) == (True, 1, 1)
    assert (ok2, c2, s2) == (True, 2, 2)
    assert ok3 is False and "額度" in msg3 and (c3, s3) == (2, 2)
    assert (ok4, c4, s4) == (True, 1, 3)
    assert ok5 is False and "全站" in msg5

    # 測試白話報告快取讀寫
    upsert_call_scores(
        engine,
        [
            {
                "event_id": "TEST_2026_Q1",
                "symbol": "TEST",
                "year": 2026,
                "quarter": 1,
                "call_date": "2026-05-01",
                "source": "unit_test",
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "prompt_version": "v2",
                "prepared_optimism": 70.0,
                "qa_optimism": 64.0,
                "optimism_score": 67.0,
                "qa_tone_drop": -6.0,
                "ambiguity_score": 40.0,
                "qa_evasiveness": 35.0,
                "guidance_revision": 1.0,
                "tier": TIER_GREEN,
            }
        ],
    )
    save_plain_report(engine, "TEST_2026_Q1", {"headline": "測試快取"}, "narrator_v1", "gpt-4o-mini-2024-07-18")
    cached = get_plain_report(engine, "TEST_2026_Q1")
    assert cached is not None and cached["report"]["headline"] == "測試快取"


@pytest.mark.skipif(not DEFAULT_SQLITE_PATH.exists(), reason="尚未執行 migrate_history.py")
def test_migrated_sqlite_golden_parity_with_legacy_parquets() -> None:
    """驗證遷移後之本機 SQLite 與母專案既有特徵表完全一致（float16 向量偏移誤差 < 1e-3）。"""
    engine = create_db_engine(f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}")
    counts = count_table_rows(engine)
    assert counts["call_scores"] >= 4412
    assert counts["section_embeddings"] == counts["call_scores"]

    # 確認瘦身資料庫大小遠低於 Supabase 500 MB 免費上限
    db_mb = DEFAULT_SQLITE_PATH.stat().st_size / (1024 * 1024)
    assert db_mb < 60.0, f"SQLite 資料庫過大：{db_mb:.2f} MB"

    llm_df = pq.read_table(LEGACY_LLM_FEATURES_PATH).to_pandas().set_index("event_id")
    drift_df = pq.read_table(LEGACY_EMBED_DRIFT_PATH).to_pandas().set_index("event_id")

    latest = get_latest_calls(engine, limit=20)
    assert len(latest) == 20
    assert latest[0]["call_date"] >= latest[-1]["call_date"]

    # 抽檢 4 檔跨產業代表股：重算自身近 4 季差值與 float16 語義偏移，比對母專案原檔
    for sym in ("AAPL", "NVDA", "XOM", "JPM"):
        hist = get_company_history(engine, sym, limit=12)
        embs = get_company_embeddings(engine, sym, limit=12)
        assert len(hist) >= 6 and len(embs) == len(hist)

        target = hist[-1]
        eid = target["event_id"]
        deltas = compute_company_deltas(
            target["prepared_optimism"],
            target["qa_optimism"],
            hist[:-1],
        )
        legacy_opt4q = float(llm_df.loc[eid, "opt_vs_trailing_4q_mean"])
        assert abs(deltas["opt_vs_trailing_4q_mean"] - legacy_opt4q) < 1e-4

        drifts = compute_embedding_drifts(embs[-1]["prep_vec"], embs[-1]["qa_vec"], embs[:-1])
        for col in ("prep_qa_divergence", "qoq_prep_drift", "prep_drift_vs_4q_centroid"):
            legacy_val = float(drift_df.loc[eid, col])
            assert abs(drifts[col] - legacy_val) < 1e-3, (
                f"{eid} {col} float16 偏移過大：{drifts[col]} vs {legacy_val}"
            )
