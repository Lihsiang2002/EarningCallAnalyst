"""Stage 1 即時 OpenAI 語義評分、區段 Embedding 池化與重點場次原文補抽模組。

嚴格遵守設定檔鎖定模型快照（MODEL_LOCK），提供可注入 client 介面以便離線 Mock 測試。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np
import yaml

from config.settings import MODEL_LOCK, load_env


T = TypeVar("T")

SCORE_REQUIRED_KEYS: Tuple[str, ...] = (
    "prepared_optimism",
    "qa_optimism",
    "ambiguity_score",
    "qa_evasiveness",
    "guidance_revision",
    "optimistic_quote",
    "evasive_quote",
    "brief_rationale",
)

SCORE_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "earnings_call_sentiment_v2",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "prepared_optimism": {"type": "integer"},
                "qa_optimism": {"type": "integer"},
                "ambiguity_score": {"type": "integer"},
                "qa_evasiveness": {"type": "integer"},
                "guidance_revision": {"type": "integer", "enum": [-2, -1, 0, 1, 2]},
                "optimistic_quote": {"type": "string"},
                "evasive_quote": {"type": "string"},
                "brief_rationale": {"type": "string"},
            },
            "required": list(SCORE_REQUIRED_KEYS),
            "additionalProperties": False,
        },
    },
}

EXTRA_QUOTES_RESPONSE_FORMAT: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "earnings_call_extra_quotes_v1",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "bullish_quotes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section": {"type": "string", "enum": ["PREPARED", "QA"]},
                            "speaker": {"type": "string"},
                            "text": {"type": "string"},
                            "reason_zh": {"type": "string"},
                        },
                        "required": ["section", "speaker", "text", "reason_zh"],
                        "additionalProperties": False,
                    },
                },
                "warning_quotes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section": {"type": "string", "enum": ["PREPARED", "QA"]},
                            "speaker": {"type": "string"},
                            "text": {"type": "string"},
                            "reason_zh": {"type": "string"},
                        },
                        "required": ["section", "speaker", "text", "reason_zh"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["bullish_quotes", "warning_quotes"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class ScoreResult:
    """Stage 1A 結構化五維語義評分輸出。"""

    prepared_optimism: int
    qa_optimism: int
    ambiguity_score: int
    qa_evasiveness: int
    guidance_revision: int
    optimistic_quote: str
    evasive_quote: str
    brief_rationale: str
    model_snapshot: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class EmbedResult:
    """Stage 1B 區段單位向量輸出。"""

    prep_vec: Optional[np.ndarray]
    qa_vec: Optional[np.ndarray]
    embed_model: str
    total_tokens: int


def load_yaml_prompt(path: Path) -> Dict[str, Any]:
    """讀取版本化 Prompt YAML 模板並執行 Fail-Fast 欄位驗證。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 Prompt 模板：{path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Prompt 格式異常：{path}")
    for k in ("version", "system_prompt", "user_prompt_template"):
        if not cfg.get(k):
            raise ValueError(f"Prompt 缺少必要欄位 {k}：{path}")
    return cfg


def create_openai_client(api_key: Optional[str] = None) -> Any:
    """建立 OpenAI 官方同步客戶端（優先採用傳入之 BYOK 金鑰，否則自環境變數載入）。"""
    from openai import OpenAI

    if not api_key:
        load_env()
        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("未設定 OPENAI_API_KEY，請檢查 .env 或於介面輸入 API Key。")
    return OpenAI(api_key=api_key, timeout=MODEL_LOCK.request_timeout_sec)


def call_with_retry(
    fn: Callable[[], T],
    max_retries: int = MODEL_LOCK.max_retries,
    backoff_base: float = MODEL_LOCK.retry_backoff_base_sec,
) -> T:
    """指數退避重試包裝器，應對 API 暫時性限流或逾時。"""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
    assert last_err is not None
    raise last_err


def validate_score_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """嚴格驗證 Stage 1A LLM 輸出欄位型別與數值邊界（Fail-Fast）。"""
    missing = [k for k in SCORE_REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(f"LLM 評分回傳缺少必要欄位：{missing}")

    for k in ("prepared_optimism", "qa_optimism", "ambiguity_score", "qa_evasiveness"):
        v = payload[k]
        if isinstance(v, bool) or not isinstance(v, int) or not (0 <= v <= 100):
            raise ValueError(f"分數欄位 {k} 超出 0–100 整數邊界：{v!r}")

    g = payload["guidance_revision"]
    if isinstance(g, bool) or not isinstance(g, int) or g not in (-2, -1, 0, 1, 2):
        raise ValueError(f"guidance_revision 超出 [-2, 2] 整數邊界：{g!r}")

    for k in ("optimistic_quote", "evasive_quote", "brief_rationale"):
        if not isinstance(payload[k], str):
            raise ValueError(f"文字欄位 {k} 型別錯誤：{type(payload[k])}")

    return payload


def score_transcript_sync(
    prepared_anon: str,
    qa_anon: str,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
) -> ScoreResult:
    """對單場去識別化文本執行鎖定版 gpt-4o-mini 五維評分。"""
    cli = client or create_openai_client(api_key=api_key)
    prompt_cfg = load_yaml_prompt(MODEL_LOCK.score_prompt_path)

    qa_text = qa_anon.strip() if qa_anon.strip() else "(No Q&A session detected in this transcript.)"
    user_msg = prompt_cfg["user_prompt_template"].format(
        prepared_remarks_anon=prepared_anon.strip(),
        qa_session_anon=qa_text,
    )

    resp = call_with_retry(
        lambda: cli.chat.completions.create(
            model=MODEL_LOCK.score_model,
            temperature=MODEL_LOCK.score_temperature,
            seed=MODEL_LOCK.score_seed,
            max_completion_tokens=MODEL_LOCK.score_max_tokens,
            response_format=SCORE_RESPONSE_FORMAT,
            messages=[
                {"role": "system", "content": prompt_cfg["system_prompt"]},
                {"role": "user", "content": user_msg},
            ],
        )
    )

    content = resp.choices[0].message.content or ""
    payload = validate_score_payload(json.loads(content))
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)

    return ScoreResult(
        prepared_optimism=int(payload["prepared_optimism"]),
        qa_optimism=int(payload["qa_optimism"]),
        ambiguity_score=int(payload["ambiguity_score"]),
        qa_evasiveness=int(payload["qa_evasiveness"]),
        guidance_revision=int(payload["guidance_revision"]),
        optimistic_quote=payload["optimistic_quote"].strip(),
        evasive_quote=payload["evasive_quote"].strip(),
        brief_rationale=payload["brief_rationale"].strip(),
        model_snapshot=str(getattr(resp, "model", MODEL_LOCK.score_model) or MODEL_LOCK.score_model),
        prompt_version=str(prompt_cfg["version"]),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
    )


# ==================== Stage 1B：零截斷切塊與 Token 加權池化 Embedding ====================
def chunk_text_by_budget(
    text: str,
    max_words: int = MODEL_LOCK.embed_max_chunk_words,
    max_chars: int = MODEL_LOCK.embed_max_chunk_chars,
) -> List[str]:
    """將長文本安全切分為不超過預算之非重疊區塊（零截斷，確保低於 8,191 token）。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars and len(cleaned.split()) <= max_words:
        return [cleaned]

    words = cleaned.split()
    chunks: List[str] = []
    cur_words: List[str] = []
    cur_chars = 0

    for w in words:
        if len(w) > max_chars:
            if cur_words:
                chunks.append(" ".join(cur_words))
                cur_words, cur_chars = [], 0
            for start in range(0, len(w), max_chars):
                chunks.append(w[start : start + max_chars])
            continue

        add_len = len(w) + (1 if cur_words else 0)
        if cur_words and (len(cur_words) >= max_words or cur_chars + add_len > max_chars):
            chunks.append(" ".join(cur_words))
            cur_words = [w]
            cur_chars = len(w)
        else:
            cur_words.append(w)
            cur_chars += add_len

    if cur_words:
        chunks.append(" ".join(cur_words))
    return chunks


def pool_and_normalize_vectors(
    vectors: Sequence[Sequence[float] | np.ndarray],
    weights: Sequence[float],
    expected_dim: int = MODEL_LOCK.embed_dimensions,
) -> np.ndarray:
    """依區塊字數／權重做加權平均池化並 L2 正規化（與歷史 05_embed_drift.py 一致）。"""
    if not vectors:
        raise ValueError("vectors 不可為空。")
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"向量維度異常：{arr.shape}，預期 (*, {expected_dim})")
    w = np.asarray(weights, dtype=np.float64)
    if w.size != len(vectors) or np.any(w <= 0):
        w = np.ones(len(vectors), dtype=np.float64)
    pooled = np.average(arr, axis=0, weights=w)
    norm = float(np.linalg.norm(pooled))
    if norm <= 1e-12:
        raise ValueError("池化後向量範數接近 0，無法正規化。")
    return (pooled / norm).astype(np.float32)


def embed_transcript_sections_sync(
    prepared_anon: str,
    qa_anon: str,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
) -> EmbedResult:
    """單次批次呼叫 OpenAI Embeddings，計算 Prepared 與 Q&A 區段單位向量。"""
    prep_chunks = chunk_text_by_budget(prepared_anon)
    qa_chunks = chunk_text_by_budget(qa_anon)
    all_chunks = prep_chunks + qa_chunks
    if not all_chunks:
        return EmbedResult(prep_vec=None, qa_vec=None, embed_model=MODEL_LOCK.embed_model, total_tokens=0)

    cli = client or create_openai_client(api_key=api_key)
    resp = call_with_retry(
        lambda: cli.embeddings.create(
            model=MODEL_LOCK.embed_model,
            input=all_chunks,
        )
    )

    ordered_data = sorted(resp.data, key=lambda d: int(getattr(d, "index", 0)))
    all_vecs = [np.asarray(d.embedding, dtype=np.float32) for d in ordered_data]
    if len(all_vecs) != len(all_chunks):
        raise ValueError(f"Embedding 回傳筆數異常：{len(all_vecs)} vs {len(all_chunks)}")

    n_prep = len(prep_chunks)
    prep_vec = (
        pool_and_normalize_vectors(all_vecs[:n_prep], [len(c.split()) for c in prep_chunks])
        if n_prep > 0
        else None
    )
    qa_vec = (
        pool_and_normalize_vectors(all_vecs[n_prep:], [len(c.split()) for c in qa_chunks])
        if qa_chunks
        else None
    )

    usage = getattr(resp, "usage", None)
    tot_tok = int(getattr(usage, "total_tokens", getattr(usage, "prompt_tokens", 0)) or 0)
    return EmbedResult(
        prep_vec=prep_vec,
        qa_vec=qa_vec,
        embed_model=MODEL_LOCK.embed_model,
        total_tokens=tot_tok,
    )


# ==================== 重點場次（綠／黃／紅燈）補抽 2-3 句原文證據 ====================
def extract_extra_raw_quotes_sync(
    symbol: str,
    company_name: str,
    year: int,
    quarter: int,
    prepared_raw: str,
    qa_raw: str,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
    max_section_chars: int = 32000,
) -> Tuple[Dict[str, List[Dict[str, str]]], int]:
    """針對重點場次於原文中補抽 2-3 句正向承諾與警戒閃躲句（附講者、區段與繁中短理由）。"""
    cli = client or create_openai_client(api_key=api_key)
    prompt_cfg = load_yaml_prompt(MODEL_LOCK.extra_quotes_prompt_path)

    prep_clip = (prepared_raw or "").strip()[:max_section_chars]
    qa_clip = (qa_raw or "").strip()[:max_section_chars] or "(No Q&A session detected.)"
    user_msg = prompt_cfg["user_prompt_template"].format(
        symbol=symbol,
        company_name=company_name or symbol,
        year=year,
        quarter=quarter,
        prepared_raw=prep_clip,
        qa_raw=qa_clip,
    )

    resp = call_with_retry(
        lambda: cli.chat.completions.create(
            model=MODEL_LOCK.extra_quotes_model,
            temperature=0.0,
            seed=MODEL_LOCK.score_seed,
            max_completion_tokens=MODEL_LOCK.extra_quotes_max_tokens,
            response_format=EXTRA_QUOTES_RESPONSE_FORMAT,
            messages=[
                {"role": "system", "content": prompt_cfg["system_prompt"]},
                {"role": "user", "content": user_msg},
            ],
        )
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    usage = getattr(resp, "usage", None)
    tot_tok = int(getattr(usage, "total_tokens", 0) or 0)
    return {
        "bullish_quotes": list(data.get("bullish_quotes") or [])[:3],
        "warning_quotes": list(data.get("warning_quotes") or [])[:3],
    }, tot_tok
