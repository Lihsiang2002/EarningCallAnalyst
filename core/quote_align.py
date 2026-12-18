"""去識別化引文還原模組（零 API 費用）。

將 Stage 1 在去識別化文本 (*_anon) 上抽出的引文（內含 [COMPANY]、[PRODUCT]、
[EXECUTIVE]、[ANALYST]、[YEAR]、[CURRENT_QUARTER] 等佔位符）透過雙層演算法
對齊回原始文本 (*_raw) 中的真實英文句子：
1. 第一層：正則錨點精準還原（把佔位符視為萬用字元，極快且 100% 保留真實原文）。
2. 第二層：去佔位符後以詞彙覆蓋率 + SequenceMatcher 滑動句窗模糊比對。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

from config.settings import RADAR_RULES


_PLACEHOLDER_RX = re.compile(
    r"\[(?:COMPANY|PRODUCT|EXECUTIVE|ANALYST|YEAR|FISCAL_YEAR|CURRENT_QUARTER)\]",
    flags=re.IGNORECASE,
)
_WORD_RX = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", flags=re.IGNORECASE)
_SPACE_RX = re.compile(r"\s+")
# 句點切分（避開常見縮寫 Mr./Ms./Dr./U.S./Inc. 與小數點 $1.5）
_SENT_SPLIT_RX = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bU\.S)(?<!\bInc)(?<!\d)([.!?])\s+(?=[A-Z0-9\"'$])")
_SPEAKER_PREFIX_RX = re.compile(r"^[A-Z][A-Za-z\.\-\s]{1,50}:\s*")


@dataclass(frozen=True)
class QuoteAlignmentResult:
    """單句引文還原結果。"""

    raw_quote: str
    aligned: bool
    method: str
    score: float
    section: str  # "PREPARED" | "QA" | "UNKNOWN"


def has_placeholders(text: str) -> bool:
    """檢查句子是否仍包含去識別化佔位符。"""
    return bool(_PLACEHOLDER_RX.search(text or ""))


def _normalize_spaces(text: str) -> str:
    return _SPACE_RX.sub(" ", (text or "").strip())


def _tokenize_content(text: str) -> List[str]:
    stripped = _PLACEHOLDER_RX.sub(" ", text or "")
    return _WORD_RX.findall(stripped.lower())


def _split_sentences(raw_text: str) -> List[str]:
    """將逐字稿區段切成乾淨句子清單，保留真實原文並剝除段落講者前綴。"""
    sentences: List[str] = []
    for para in (raw_text or "").splitlines():
        line = _normalize_spaces(para)
        if not line:
            continue
        line = _SPEAKER_PREFIX_RX.sub("", line).strip()
        if not line:
            continue
        parts = _SENT_SPLIT_RX.split(line)
        # re.split 含捕獲群組 [sent0, punct0, sent1, punct1, ...]
        buf: List[str] = []
        i = 0
        while i < len(parts):
            seg = parts[i].strip()
            punct = parts[i + 1] if i + 1 < len(parts) else ""
            if seg:
                buf.append(f"{seg}{punct}".strip())
            i += 2
        sentences.extend(buf)
    return sentences


def _try_regex_anchor_match(anon_quote: str, raw_text: str) -> Optional[str]:
    """第一層：把去識別化佔位符轉成受限萬用字元，於原文精準定位原句。"""
    q = _normalize_spaces(anon_quote).strip("\"'“”")
    if len(q) < 12 or not raw_text:
        return None

    parts = _PLACEHOLDER_RX.split(q)
    # 必須有足夠的非佔位符字元才啟用正則錨點，防止誤命中
    literal_chars = sum(len(p.strip()) for p in parts)
    if literal_chars < 15:
        return None

    escaped_parts: List[str] = []
    for p in parts:
        # 允許空白差異與智慧引號差異
        ep = re.escape(p)
        ep = re.sub(r"\\ +", r"\\s+", ep)
        ep = ep.replace("\\'", r"['’]")
        escaped_parts.append(ep)

    # 允許公司縮寫含句點（如 Apple Inc. / U.S.），僅在遇到句點＋空白＋大寫字母時視為句尾
    wildcard = r"(?:(?!\.\s+(?-i:[A-Z]))[^\n]){1,70}?"
    pattern_str = wildcard.join(escaped_parts)
    # 若引文開頭本身就是佔位符（如 "[COMPANY] expects..."），改從句首／講者冒號後錨定整個實體名稱
    if parts and not parts[0].strip():
        rest_pattern = wildcard.join(escaped_parts[1:])
        pattern_str = rf"(?:^|(?<=[.!?]\s)|(?<=:\s)){wildcard}{rest_pattern}"

    try:
        m = re.search(pattern_str, raw_text, flags=re.IGNORECASE | re.MULTILINE)
    except re.error:
        return None
    if not m:
        return None

    matched = _normalize_spaces(m.group(0))
    # 過濾異常膨脹匹配
    if len(matched) > max(len(q) * 2.2, len(q) + 120):
        return None
    return matched


def _try_fuzzy_sentence_match(
    anon_quote: str,
    sentences: List[str],
    min_score: float = RADAR_RULES.quote_align_min_score,
    max_window: int = RADAR_RULES.quote_max_window_sentences,
) -> Optional[Tuple[str, float]]:
    """第二層：以非佔位符關鍵詞重疊快速篩選候選句，再用 SequenceMatcher 精算最高分。"""
    q_tokens = _tokenize_content(anon_quote)
    if len(q_tokens) < 4 or not sentences:
        return None
    q_set = set(q_tokens)
    q_clean = " ".join(q_tokens)

    # 先快速算單句詞彙重疊，找出前 8 個最可能起點索引（大幅加速 4,412 場批次遷移）
    sent_token_sets = [set(_tokenize_content(s)) for s in sentences]
    scored_starts: List[Tuple[float, int]] = []
    for idx, s_set in enumerate(sent_token_sets):
        if not s_set:
            continue
        overlap = len(q_set & s_set)
        if overlap < 2:
            continue
        recall = overlap / len(q_set)
        scored_starts.append((recall, idx))

    if not scored_starts:
        return None
    scored_starts.sort(key=lambda x: x[0], reverse=True)
    top_starts = [idx for _, idx in scored_starts[:8]]

    best_text: Optional[str] = None
    best_score: float = 0.0

    for start in top_starts:
        for win in range(1, max_window + 1):
            end = start + win
            if end > len(sentences):
                break
            cand = " ".join(sentences[start:end])
            c_tokens = _tokenize_content(cand)
            if not c_tokens:
                continue
            # 長度懸殊直接跳過，避免把整段話誤當成單句引文
            if len(c_tokens) > max(len(q_tokens) * 2.6, len(q_tokens) + 25):
                continue

            c_set = set(c_tokens)
            token_recall = len(q_set & c_set) / len(q_set)
            token_prec = len(q_set & c_set) / len(c_set)
            if token_recall < 0.45:
                continue
            seq_ratio = SequenceMatcher(None, q_clean, " ".join(c_tokens)).ratio()
            combined = 0.45 * token_recall + 0.20 * token_prec + 0.35 * seq_ratio
            if combined > best_score:
                best_score = combined
                best_text = cand

    if best_text is not None and best_score >= min_score:
        return _normalize_spaces(best_text), round(best_score, 4)
    return None


def align_quote_to_raw(
    anon_quote: Optional[str],
    prepared_raw: str,
    qa_raw: str,
    prefer_section: str = "PREPARED",
    prepared_sentences: Optional[List[str]] = None,
    qa_sentences: Optional[List[str]] = None,
    min_score: float = RADAR_RULES.quote_align_min_score,
) -> QuoteAlignmentResult:
    """將去識別化引文還原為原始文本中的真實句子。

    若傳入預先切好的 prepared_sentences / qa_sentences，可避免同一場重複切句以提升批次效能。
    """
    q = _normalize_spaces(anon_quote or "")
    if not q:
        return QuoteAlignmentResult(
            raw_quote="",
            aligned=False,
            method="empty",
            score=0.0,
            section="UNKNOWN",
        )

    sections = (
        [("PREPARED", prepared_raw, prepared_sentences), ("QA", qa_raw, qa_sentences)]
        if prefer_section.upper() == "PREPARED"
        else [("QA", qa_raw, qa_sentences), ("PREPARED", prepared_raw, prepared_sentences)]
    )

    # 第一層：精準正則錨點對齊
    for sec_name, sec_text, _ in sections:
        if not sec_text:
            continue
        matched = _try_regex_anchor_match(q, sec_text)
        if matched:
            return QuoteAlignmentResult(
                raw_quote=matched,
                aligned=True,
                method="regex_anchor",
                score=1.0,
                section=sec_name,
            )

    # 第二層：模糊句窗比對
    best_overall: Optional[Tuple[str, float, str]] = None
    for sec_name, sec_text, cached_sents in sections:
        if not sec_text:
            continue
        sents = cached_sents if cached_sents is not None else _split_sentences(sec_text)
        fuzzy = _try_fuzzy_sentence_match(q, sents, min_score=min_score)
        if fuzzy:
            cand_text, cand_score = fuzzy
            if best_overall is None or cand_score > best_overall[1]:
                best_overall = (cand_text, cand_score, sec_name)

    if best_overall is not None:
        return QuoteAlignmentResult(
            raw_quote=best_overall[0],
            aligned=True,
            method="fuzzy_sentence",
            score=best_overall[1],
            section=best_overall[2],
        )

    # 保守回落：若無佔位符且原文精準不可得，保留原句並標記 aligned=False
    return QuoteAlignmentResult(
        raw_quote=q,
        aligned=False,
        method="fallback_unaligned",
        score=0.0,
        section="UNKNOWN",
    )


def align_call_quotes(
    optimistic_quote_anon: Optional[str],
    evasive_quote_anon: Optional[str],
    prepared_raw: str,
    qa_raw: str,
) -> Tuple[QuoteAlignmentResult, QuoteAlignmentResult]:
    """一次還原單場法說會的看多引文與閃躲警戒引文（共用句切結果）。"""
    prep_sents = _split_sentences(prepared_raw)
    qa_sents = _split_sentences(qa_raw)
    opt_res = align_quote_to_raw(
        optimistic_quote_anon,
        prepared_raw=prepared_raw,
        qa_raw=qa_raw,
        prefer_section="PREPARED",
        prepared_sentences=prep_sents,
        qa_sentences=qa_sents,
    )
    evas_res = align_quote_to_raw(
        evasive_quote_anon,
        prepared_raw=prepared_raw,
        qa_raw=qa_raw,
        prefer_section="QA",
        prepared_sentences=prep_sents,
        qa_sentences=qa_sents,
    )
    return opt_res, evas_res
