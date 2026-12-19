"""專案單一事實來源設定模組（Single Source of Truth）。

集中管理路徑、資料庫連線、鎖定模型快照、嚴格因果 240 場分位規則、
四級燈號門檻、以及 Public Beta 防刷護欄設定。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ==================== 專案路徑 ====================
APP_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = APP_ROOT / "config"
PROMPTS_DIR: Path = CONFIG_DIR / "prompts"
UNIVERSE_PATH: Path = CONFIG_DIR / "universe.json"
REDACT_DICT_PATH: Path = CONFIG_DIR / "redact_dict.json"

LOCAL_DATA_DIR: Path = APP_ROOT / "data"
DEFAULT_SQLITE_PATH: Path = LOCAL_DATA_DIR / "radar.db"

# 唯讀參照母專案既有研究資料（僅供一次性 migrate_history.py 使用，絕不寫入或覆寫）
PARENT_DATA_DIR: Path = APP_ROOT.parent / "data"
LEGACY_CLEAN_DIR: Path = PARENT_DATA_DIR / "02_clean" / "transcripts_clean"
LEGACY_LLM_FEATURES_PATH: Path = PARENT_DATA_DIR / "04_features" / "llm_features.parquet"
LEGACY_EMBED_DRIFT_PATH: Path = PARENT_DATA_DIR / "04_features" / "embed_drift_features.parquet"
LEGACY_SECTION_EMBED_PATH: Path = PARENT_DATA_DIR / "04_features" / "section_embeddings.parquet"

ENV_FILE_CANDIDATES: Tuple[Path, ...] = (
    APP_ROOT / ".env",
    APP_ROOT.parent / "config.env",
    APP_ROOT.parent / ".env",
)


# ==================== 模型與 Prompt 鎖定設定 ====================
@dataclass(frozen=True)
class ModelLockSettings:
    """鎖定具體模型版本與推論參數，避免上游靜默更新導致 240 場分數基線飄移。"""

    score_model: str = "gpt-4o-mini-2024-07-18"
    score_prompt_version: str = "v2"
    score_prompt_path: Path = PROMPTS_DIR / "extract_v2.yaml"
    score_temperature: float = 0.0
    score_seed: int = 42
    score_max_tokens: int = 500

    embed_model: str = "text-embedding-3-small"
    embed_dimensions: int = 1536
    embed_max_chunk_words: int = 3500
    embed_max_chunk_chars: int = 20000

    extra_quotes_model: str = "gpt-4o-mini-2024-07-18"
    extra_quotes_prompt_version: str = "quotes_extra_v1"
    extra_quotes_prompt_path: Path = PROMPTS_DIR / "quotes_extra_v1.yaml"
    extra_quotes_max_tokens: int = 700

    narrator_model: str = "gpt-4o-mini-2024-07-18"
    narrator_prompt_version: str = "narrator_v1"
    narrator_prompt_path: Path = PROMPTS_DIR / "narrator_v1.yaml"
    narrator_temperature: float = 0.2
    narrator_max_tokens: int = 1100

    request_timeout_sec: float = 90.0
    max_retries: int = 3
    retry_backoff_base_sec: float = 2.0


# ==================== 嚴格因果 240 場分位與四級燈號規則 ====================
@dataclass(frozen=True)
class RadarRuleSettings:
    """基於 3,054 場 OOS 實證鎖定之因果門檻與燈號定義（嚴禁未來資料洩漏）。"""

    causal_lookback_calls: int = 240  # 嚴格早於 call_date 之最近 240 場全市場法說會
    causal_min_history: int = 30      # 歷史場數不足此數時不產出 PR 分位
    trailing_quarters_window: int = 4 # 自身過去 4 季基線視窗
    trailing_quarters_min: int = 2    # 至少需 2 季歷史才計算自身改善差值

    # 四級燈號分位門檻（0-100 PR 尺度）
    green_opt_vs_4q_pr: float = 80.0  # opt_vs_trailing_4q_mean >= P80
    red_opt_vs_4q_pr: float = 20.0    # opt_vs_trailing_4q_mean <= P20
    red_amb_pr: float = 85.0          # ambiguity_score >= P85
    red_evas_pr: float = 85.0         # qa_evasiveness >= P85
    yellow_drift_pr: float = 85.0     # prep_drift_vs_4q_centroid 或 qoq_prep_drift >= P85

    # 原文引文模糊對齊門檻
    quote_align_min_score: float = 0.52
    quote_max_window_sentences: int = 3


# ==================== 燈號常數 ====================
TIER_GREEN: str = "GREEN_CANDIDATE"
TIER_YELLOW: str = "YELLOW_SHIFT"
TIER_RED: str = "RED_FLAG"
TIER_NEUTRAL: str = "NEUTRAL"
TIER_COLD_START: str = "COLD_START"

TIER_META: Dict[str, Dict[str, str]] = {
    TIER_GREEN: {
        "emoji": "🟢",
        "label_zh": "優先觀察候選",
        "short_desc": "語氣顯著優於自身過去四季（>= P80），且無模糊或 Q&A 閃躲紅燈",
    },
    TIER_YELLOW: {
        "emoji": "🟡",
        "label_zh": "敘事突變觀察",
        "short_desc": "本季管理層談話主題與過去四季出現顯著語義偏移（>= P85），建議細讀原句",
    },
    TIER_RED: {
        "emoji": "🔴",
        "label_zh": "警戒避雷",
        "short_desc": "語氣相對自身過去四季顯著轉弱（<= P20），或同時出現高度模糊與 Q&A 閃躲",
    },
    TIER_NEUTRAL: {
        "emoji": "⚪",
        "label_zh": "常態中性",
        "short_desc": "語氣與過去四季基準相近，無明顯轉強或異常警戒訊號",
    },
    TIER_COLD_START: {
        "emoji": "🧊",
        "label_zh": "新標的初次建檔",
        "short_desc": "資料庫尚缺少該公司過去四季基線，僅顯示當季絕對分數與紅燈檢核",
    },
}


# ==================== 文本清洗與雙區塊切分規則 ====================
@dataclass(frozen=True)
class CleanSettings:
    """法說會 Prepared/Q&A 雙區塊切分與品質門檻（與歷史 4,412 場處理基準完全一致）。"""

    header_speaker_labels: Tuple[str, ...] = (
        "executives",
        "analysts",
        "corporate participants",
        "conference call participants",
        "company participants",
        "presentation",
    )
    qa_handoff_patterns: Tuple[str, ...] = (
        r"question[\s\-]+and[\s\-]+answer",
        r"\bq\s*&\s*a\b",
        r"first question comes from",
        r"our first question",
        r"open the (?:floor|line|lines|call) for questions",
        r"open it up (?:for|to) questions",
        r"we will now begin the question",
        r"(?:happy|pleased|ready) to take (?:your )?questions",
        r"ready for (?:your )?questions",
        r"concludes our (?:formal|prepared) (?:remarks|comments)",
        r"\[operator instructions?\]",
        r"we(?:'ll| will) (?:go|move) first to",
        r"limit yourself to one",
        r"turn (?:the call )?(?:back )?over to (?:the )?operator",
    )
    min_prepared_words_before_qa: int = 200
    min_qa_words: int = 80
    min_total_words: int = 250


# ==================== Public Beta 防刷護欄設定 ====================
@dataclass(frozen=True)
class GuardrailSettings:
    """貼上即時分析頁面之安全與費用上限設定。"""

    min_paste_chars: int = 800
    max_paste_chars: int = 45000
    default_daily_client_limit: int = 3
    default_daily_site_limit: int = 30


MODEL_LOCK = ModelLockSettings()
RADAR_RULES = RadarRuleSettings()
CLEAN_CFG = CleanSettings()
GUARDRAILS = GuardrailSettings()


def load_env(override: bool = False) -> Optional[Path]:
    """依序載入環境變數檔（優先 earnings_radar/.env，其次母專案 config.env）。"""
    from dotenv import load_dotenv

    first_loaded: Optional[Path] = None
    for path in ENV_FILE_CANDIDATES:
        if path.exists():
            load_dotenv(dotenv_path=path, override=(override if first_loaded is None else False))
            if first_loaded is None:
                first_loaded = path
    return first_loaded


def normalize_database_url(url: str) -> str:
    """統一將 postgres:// 或無驅動前綴之 postgresql:// 轉為 postgresql+psycopg2://（相容 SQLAlchemy 2.0/2.1）。"""
    u = url.strip()
    if u.startswith("postgres://"):
        return "postgresql+psycopg2://" + u[len("postgres://") :]
    if u.startswith("postgresql://"):
        return "postgresql+psycopg2://" + u[len("postgresql://") :]
    return u


def get_database_url(override_url: Optional[str] = None) -> str:
    """解析資料庫連線字串（未設定 DATABASE_URL 時自動回落至本機 SQLite）。"""
    if override_url:
        return normalize_database_url(override_url)
    env_url = (os.getenv("DATABASE_URL") or "").strip()
    if env_url:
        # 相容部分平台提供 postgres:// 前綴，SQLAlchemy 2.x 需 postgresql://
        if env_url.startswith("postgres://"):
            return normalize_database_url(env_url)
        return normalize_database_url(env_url)
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


def load_universe() -> Dict[str, Any]:
    """讀取目標 120 檔 S&P 500 股票池與更名映射。"""
    with UNIVERSE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_redact_dict() -> Dict[str, Any]:
    """讀取去識別化品牌／產品字典。"""
    with REDACT_DICT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
