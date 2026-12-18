"""Phase 3 測試：貼上文字解析器、三大逐字稿 API Adapter 與每日增量收集腳本（全離線 Mock，零 API 費用）。"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_APP_ROOT = Path(__file__).resolve().parent.parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from core.adapters import providers
from core.adapters.paste_parser import build_incoming_from_paste, parse_raw_text_to_segments
from core.db import count_table_rows, create_db_engine, init_db, upsert_call_scores
from core.pipeline import IncomingCall
from scripts.daily_ingest import run_daily_ingest
from tests.test_pipeline_e2e import _MockOpenAIClient, _sample_incoming_call, _seed_db_with_history


def test_paste_parser_handles_three_formats_and_guardrails() -> None:
    # 格式 A：冒號前綴
    segs_a = parse_raw_text_to_segments(
        "Tim Cook - CEO: Good afternoon everyone.\nOperator: We will now begin Q&A."
    )
    assert segs_a[0] == {"speaker": "Tim Cook - CEO", "text": "Good afternoon everyone."}
    assert segs_a[1]["speaker"] == "Operator"

    # 格式 B：講者獨佔一行（Seeking Alpha 常見格式）
    segs_b = parse_raw_text_to_segments(
        "Satya Nadella\nWe delivered strong cloud momentum.\n\nOperator\nOur first question comes from Mark."
    )
    assert segs_b[0] == {"speaker": "Satya Nadella", "text": "We delivered strong cloud momentum."}
    assert segs_b[1]["speaker"] == "Operator"

    # 格式 C：無講者純文字段落
    segs_c = parse_raw_text_to_segments("Revenue grew 15% year over year.\n\nWe remain disciplined on costs.")
    assert len(segs_c) == 2 and all(s["speaker"] == "" for s in segs_c)

    # 字數護欄驗證
    with pytest.raises(ValueError, match="過短"):
        build_incoming_from_paste("too short", symbol="AAPL", year=2026, quarter=1, call_date="2026-05-01")
    with pytest.raises(ValueError, match="超過單次上限"):
        build_incoming_from_paste("x" * 50000, symbol="AAPL", year=2026, quarter=1, call_date="2026-05-01")

    ok = build_incoming_from_paste(
        "Tim Cook: " + ("Strong enterprise demand across regions. " * 30),
        symbol="aapl",
        year=2026,
        quarter=1,
        call_date="2026-05-01",
    )
    assert ok.event_id == "AAPL_2026_Q1" and ok.symbol == "AAPL"


def test_provider_adapters_parse_and_handle_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_resp(status: int, payload):
        class _R:
            status_code = status

            def json(self):
                return payload

            def raise_for_status(self):
                if status >= 400:
                    raise RuntimeError(f"HTTP {status}")

        return _R()

    # 1. Alpha Vantage
    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *a, **kw: _fake_resp(
            200,
            {
                "symbol": "AAPL",
                "date": "2026-05-01",
                "transcript": [
                    {"speaker": "Tim Cook", "content": "Record quarter."},
                    {"speaker": "Operator", "content": "First question please."},
                ],
            },
        ),
    )
    av = providers.fetch_transcript("alpha_vantage", "AAPL", 2026, 1, api_key="k")
    assert av is not None and av.event_id == "AAPL_2026_Q1" and len(av.structured_content) == 2

    # 2. API Ninjas（transcript_split）
    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *a, **kw: _fake_resp(
            200,
            {
                "date": 1777593600,  # 2026-05-01 UTC
                "transcript_split": [{"speaker": "CEO", "text": "Demand is strong."}],
            },
        ),
    )
    an = providers.fetch_transcript("api_ninjas", "NVDA", 2026, 1, api_key="k")
    assert an is not None and an.source == "api_ninjas" and an.call_date == "2026-05-01"

    # 3. ROIC（純文字回退）
    monkeypatch.setattr(
        providers.requests,
        "get",
        lambda *a, **kw: _fake_resp(
            200,
            [{"date": "2026-05-02", "content": "CEO: Solid margins.\nOperator: Ready for questions."}],
        ),
    )
    rc = providers.fetch_transcript("roic", "MSFT", 2026, 1, api_key="k")
    assert rc is not None and rc.source == "roic" and len(rc.structured_content) == 2

    # 4. 404 -> None；401 -> PermissionError（改寫 retry 避免測試等待）
    monkeypatch.setattr(providers, "call_with_retry", lambda fn: fn())
    monkeypatch.setattr(providers.requests, "get", lambda *a, **kw: _fake_resp(404, {}))
    assert providers.fetch_transcript("roic", "NONE", 2026, 1, api_key="k") is None

    monkeypatch.setattr(providers.requests, "get", lambda *a, **kw: _fake_resp(401, {}))
    with pytest.raises(PermissionError):
        providers.fetch_transcript("api_ninjas", "AAPL", 2026, 1, api_key="bad")


def test_daily_ingest_skips_existing_supports_dry_run_and_cold_archive(tmp_path: Path) -> None:
    db_path = tmp_path / "ingest.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = _seed_db_with_history(db_path)

    # 先塞入一筆已存在的 AAPL_2025_Q2，確認排程會跳過且絕不呼叫 fetcher
    upsert_call_scores(
        engine,
        [
            {
                "event_id": "MSFT_2025_Q2",
                "symbol": "MSFT",
                "year": 2025,
                "quarter": 2,
                "call_date": "2025-04-30",
                "source": "seed",
                "model_snapshot": "gpt-4o-mini-2024-07-18",
                "prompt_version": "v2",
                "prepared_optimism": 70.0,
                "qa_optimism": 65.0,
                "optimism_score": 67.5,
                "qa_tone_drop": -5.0,
                "ambiguity_score": 40.0,
                "qa_evasiveness": 35.0,
                "guidance_revision": 1.0,
                "tier": "NEUTRAL",
            }
        ],
    )

    fetched_symbols: list[str] = []

    def _fake_fetcher(provider: str, symbol: str, year: int, quarter: int, **kw) -> IncomingCall | None:
        fetched_symbols.append(symbol)
        if symbol == "AAPL":
            return _sample_incoming_call(f"AAPL_{year}_Q{quarter}", "AAPL", "Apple Inc.", "2025-05-02")
        return None  # 未公布

    mock_cli = _MockOpenAIClient()

    # 1. Dry-run：不寫 DB、不叫 OpenAI，且跳過已存在的 MSFT
    before = count_table_rows(engine)
    dry_stats = run_daily_ingest(
        provider="roic",
        year=2025,
        quarter=2,
        symbols=["MSFT", "AAPL", "NVDA"],
        database_url=db_url,
        dry_run=True,
        fetcher=_fake_fetcher,
        openai_client=mock_cli,
    )
    assert dry_stats["skipped_existing"] == 1
    assert dry_stats["dry_run_found"] == 1
    assert dry_stats["not_available"] == 1
    assert "MSFT" not in fetched_symbols  # 已存在標的未消耗逐字稿 API 額度
    assert count_table_rows(engine) == before
    assert sum(mock_cli.calls.values()) == 0

    # 2. 正式入庫 + 壓縮冷備份 .json.gz
    archive_dir = tmp_path / "cold_archive"
    live_stats = run_daily_ingest(
        provider="roic",
        year=2025,
        quarter=2,
        symbols=["MSFT", "AAPL", "NVDA"],
        database_url=db_url,
        dry_run=False,
        archive_dir=archive_dir,
        fetcher=_fake_fetcher,
        openai_client=mock_cli,
    )
    assert live_stats["ingested"] == 1
    assert live_stats["errors"] == []
    assert count_table_rows(engine)["call_scores"] == before["call_scores"] + 1

    gz_file = archive_dir / "AAPL_2025_Q2.json.gz"
    assert gz_file.exists()
    with gzip.open(gz_file, "rt", encoding="utf-8") as f:
        archived = json.load(f)
    assert archived["event_id"] == "AAPL_2025_Q2" and len(archived["structured_content"]) == 4
