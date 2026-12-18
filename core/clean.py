"""單筆法說會清洗、雙區塊切分（Prepared / Q&A）與三層去識別化模組。

嚴格沿用母專案已驗證之切分與去識別化規則，確保新進單筆法說會之文本分佈
與既有 4,412 場歷史基準完全一致。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from config.settings import CLEAN_CFG, load_redact_dict


_FISCAL_YEAR_RX = re.compile(
    r"\b(?:fiscal\s+year\s+(?:20\d{2}|19\d{2})|FY\s?['’]?\d{2,4})\b",
    flags=re.IGNORECASE,
)
_YEAR_RX = re.compile(r"(?<![\$,\d])(?:20(?:0[5-9]|1\d|2\d|30)|199\d)(?![,\d%])")
_QUARTER_RX = re.compile(
    r"\b(?:"
    r"Q[1-4](?:\s?['’]?\d{2,4})?|"
    r"[1-4]Q\s?['’]?\d{2,4}|"
    r"(?:first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+quarter"
    r")\b",
    flags=re.IGNORECASE,
)
_QA_HANDOFF_RXS = [re.compile(p, flags=re.IGNORECASE) for p in CLEAN_CFG.qa_handoff_patterns]
_HEADER_SPEAKER_SET = {s.lower() for s in CLEAN_CFG.header_speaker_labels}

_AMBIGUOUS_FIRST_NAMES: Set[str] = {
    "will", "mark", "bill", "may", "grant", "rich", "art", "pat", "max",
    "ray", "don", "van", "rob", "bob", "ben", "dan", "jay", "lee", "al",
    "ed", "jo", "bo", "guy", "dean", "wade", "lane", "page", "rose", "june",
    "april", "august", "chip", "cliff", "frank", "jack", "john", "drew",
    "chase", "cash", "price", "west", "north", "south", "east", "long",
}


@dataclass(frozen=True)
class CleanedTranscript:
    """單場法說會清洗結果（同時保存原文 raw 與去識別化 anon 雙軌）。"""

    prepared_raw: str
    qa_raw: str
    prepared_anon: str
    qa_anon: str
    prepared_word_count: int
    qa_word_count: int
    total_word_count: int
    qa_split_method: str
    n_executives_masked: int
    n_analysts_masked: int
    has_qa: bool


def _is_operator(speaker: str) -> bool:
    return "operator" in (speaker or "").lower()


def _extract_person_name(raw_speaker: str) -> str:
    """從含職稱之 speaker 字串抽取純淨人名（例如 'Tim Cook - CEO' -> 'Tim Cook'）。"""
    name = str(raw_speaker or "").strip()
    name = re.split(r"\s+[-–—]\s+|,\s*", name, maxsplit=1)[0].strip()
    name = re.sub(r"\s*\([^)]*\)", "", name).strip()
    return name


def split_prepared_and_qa(
    structured_content: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], str]:
    """將標準化段落陣列切分為 Prepared Remarks 與 Q&A Session，並剝離目錄頁首。"""
    body_segs: List[Dict[str, str]] = []
    for seg in structured_content:
        if not isinstance(seg, dict):
            continue
        speaker = str(seg.get("speaker", "") or "").strip()
        text = str(seg.get("text", seg.get("content", "")) or "").strip()
        if speaker.lower() in _HEADER_SPEAKER_SET:
            continue
        if speaker or text:
            body_segs.append({"speaker": speaker, "text": text})

    if not body_segs:
        return [], [], "empty_body"

    # 第一層：管理層累積字數達門檻後，比對明確 Q&A 交接提示語
    exec_words = 0
    for idx, seg in enumerate(body_segs):
        sp = seg["speaker"]
        txt = seg["text"]
        wc = len(txt.split())

        if exec_words >= CLEAN_CFG.min_prepared_words_before_qa:
            if any(rx.search(txt) for rx in _QA_HANDOFF_RXS):
                if not _is_operator(sp) and wc > 120 and idx + 1 < len(body_segs):
                    return body_segs[: idx + 1], body_segs[idx + 1 :], "tier1_exec_tail_handoff"
                return body_segs[:idx], body_segs[idx:], "tier1_handoff_marker"

        if not _is_operator(sp):
            exec_words += wc

    # 第二層：管理層已累積 >= 350 字後，第一個再次出現之 Operator 段落視為 Q&A 起點
    exec_words = 0
    for idx, seg in enumerate(body_segs):
        sp = seg["speaker"]
        wc = len(seg["text"].split())
        if _is_operator(sp) and exec_words >= 350 and idx + 2 < len(body_segs):
            return body_segs[:idx], body_segs[idx:], "tier2_operator_fallback"
        if not _is_operator(sp):
            exec_words += wc

    return body_segs, [], "no_qa_detected"


def derive_company_core_terms(
    symbol: str,
    raw_symbol: str,
    company_name: str,
    redact_dict: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """彙整目標公司的名稱別名（[COMPANY]）與代表性產品詞（[PRODUCT]）。"""
    sym_upper = symbol.strip().upper()
    entry = redact_dict.get("by_symbol", {}).get(sym_upper, {})
    aliases: Set[str] = set(entry.get("aliases", []))
    products: Set[str] = set(entry.get("products", []))

    clean_co = str(company_name or "").strip()
    if clean_co:
        aliases.add(clean_co)
        stripped = clean_co
        for suffix in redact_dict.get("corporate_suffixes", []):
            stripped = re.sub(rf",?\s*\b{re.escape(suffix)}\b\.?", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"^The\s+", "", stripped.strip(" ,."), flags=re.IGNORECASE).strip(" ,.")
        if len(stripped) >= 3:
            aliases.add(stripped)

    for s in (sym_upper, (raw_symbol or "").strip().upper()):
        if s and len(s) >= 3:
            aliases.add(s)

    sorted_aliases = sorted((a.strip() for a in aliases if len(a.strip()) >= 2), key=len, reverse=True)
    sorted_products = sorted((p.strip() for p in products if len(p.strip()) >= 2), key=len, reverse=True)
    return sorted_aliases, sorted_products


def identify_speaker_roles(
    prepared_segs: Sequence[Dict[str, str]],
    qa_segs: Sequence[Dict[str, str]],
) -> Tuple[Set[str], Set[str]]:
    """依發言區段與頻次自動區分高管名單（exec_names）與分析師名單（analyst_names）。"""
    exec_names: Set[str] = set()
    for seg in prepared_segs:
        sp = seg["speaker"]
        if sp and not _is_operator(sp):
            name = _extract_person_name(sp)
            if len(name) >= 3:
                exec_names.add(name)

    qa_counts: Counter[str] = Counter()
    for seg in qa_segs:
        sp = seg["speaker"]
        if sp and not _is_operator(sp):
            name = _extract_person_name(sp)
            if len(name) >= 3:
                qa_counts[name] += 1

    analyst_names: Set[str] = set()
    for name, cnt in qa_counts.items():
        if name in exec_names:
            continue
        if cnt >= 4:
            exec_names.add(name)
        else:
            analyst_names.add(name)
    return exec_names, analyst_names


def _compile_word_boundary_pattern(terms: Sequence[str]) -> Optional[re.Pattern[str]]:
    if not terms:
        return None
    parts = []
    for t in terms:
        esc = re.escape(t)
        left = r"\b" if t[0].isalnum() else r"(?<!\w)"
        right = r"\b" if t[-1].isalnum() else r"(?!\w)"
        parts.append(f"{left}{esc}{right}")
    return re.compile("|".join(parts), flags=re.IGNORECASE)


def deidentify_text(
    text: str,
    company_terms: Sequence[str],
    product_terms: Sequence[str],
    exec_names: Iterable[str],
    analyst_names: Iterable[str],
) -> str:
    """執行三層確定性去識別化（產品 -> 公司 -> 人名 -> 財年/季度/年份，保護金額數字）。"""
    if not text:
        return ""

    out = text

    prod_rx = _compile_word_boundary_pattern(product_terms)
    if prod_rx is not None:
        out = prod_rx.sub("[PRODUCT]", out)

    comp_rx = _compile_word_boundary_pattern(company_terms)
    if comp_rx is not None:
        out = comp_rx.sub("[COMPANY]", out)

    sorted_execs = sorted((n for n in exec_names if len(n) >= 3), key=len, reverse=True)
    exec_full_rx = _compile_word_boundary_pattern(sorted_execs)
    if exec_full_rx is not None:
        out = exec_full_rx.sub("[EXECUTIVE]", out)

    first_names: Set[str] = set()
    last_names: Set[str] = set()
    for full in sorted_execs:
        tokens = [t.strip(".") for t in full.split() if len(t.strip(".")) >= 3]
        if len(tokens) >= 2:
            fn, ln = tokens[0], tokens[-1]
            if fn.lower() not in _AMBIGUOUS_FIRST_NAMES:
                first_names.add(fn)
            if ln.lower() not in _AMBIGUOUS_FIRST_NAMES:
                last_names.add(ln)

    if last_names:
        ln_alt = "|".join(re.escape(n) for n in sorted(last_names, key=len, reverse=True))
        out = re.sub(rf"\b(?:Mr|Ms|Mrs|Dr)\.?\s+(?:{ln_alt})\b", "[EXECUTIVE]", out, flags=re.IGNORECASE)

    if first_names:
        fn_alt = "|".join(re.escape(n) for n in sorted(first_names, key=len, reverse=True))
        out = re.sub(
            rf"\b(thank you|thanks|hi|hello|hey|good morning|good afternoon|over to you),?\s+(?:{fn_alt})\b",
            r"\1, [EXECUTIVE]",
            out,
            flags=re.IGNORECASE,
        )

    sorted_analysts = sorted((n for n in analyst_names if len(n) >= 3), key=len, reverse=True)
    analyst_rx = _compile_word_boundary_pattern(sorted_analysts)
    if analyst_rx is not None:
        out = analyst_rx.sub("[ANALYST]", out)

    out = _FISCAL_YEAR_RX.sub("[FISCAL_YEAR]", out)
    out = _QUARTER_RX.sub("[CURRENT_QUARTER]", out)
    out = _YEAR_RX.sub("[YEAR]", out)
    return out


def _format_segments(
    segs: Sequence[Dict[str, str]],
    anonymize_speakers: bool,
    exec_names: Set[str],
    analyst_names: Set[str],
) -> str:
    lines: List[str] = []
    for seg in segs:
        sp = seg["speaker"]
        txt = seg["text"]
        if not txt:
            continue
        if not sp:
            lines.append(txt)
            continue
        if not anonymize_speakers:
            lines.append(f"{sp}: {txt}")
        else:
            if _is_operator(sp):
                tag = "[OPERATOR]"
            else:
                person = _extract_person_name(sp)
                if person in exec_names:
                    tag = "[EXECUTIVE]"
                elif person in analyst_names:
                    tag = "[ANALYST]"
                else:
                    tag = "[SPEAKER]"
            lines.append(f"{tag}: {txt}")
    return "\n\n".join(lines)


def clean_single_transcript(
    structured_content: Sequence[Dict[str, Any]],
    symbol: str,
    company_name: str = "",
    raw_symbol: Optional[str] = None,
    redact_dict: Optional[Dict[str, Any]] = None,
    allow_short: bool = False,
) -> CleanedTranscript:
    """單場法說會雙軌清洗入口，回傳原文（raw）與去識別化（anon）文本。"""
    if not structured_content:
        raise ValueError("structured_content 不可為空。")

    rd = redact_dict if redact_dict is not None else load_redact_dict()
    prep_segs, qa_segs, split_method = split_prepared_and_qa(structured_content)
    if not prep_segs and not qa_segs:
        raise ValueError("清洗後無有效正文段落。")

    exec_names, analyst_names = identify_speaker_roles(prep_segs, qa_segs)
    comp_terms, prod_terms = derive_company_core_terms(
        symbol=symbol,
        raw_symbol=raw_symbol or symbol,
        company_name=company_name,
        redact_dict=rd,
    )

    prep_raw = _format_segments(prep_segs, False, exec_names, analyst_names)
    qa_raw = _format_segments(qa_segs, False, exec_names, analyst_names)

    prep_anon_body = _format_segments(prep_segs, True, exec_names, analyst_names)
    qa_anon_body = _format_segments(qa_segs, True, exec_names, analyst_names)
    prep_anon = deidentify_text(prep_anon_body, comp_terms, prod_terms, exec_names, analyst_names)
    qa_anon = deidentify_text(qa_anon_body, comp_terms, prod_terms, exec_names, analyst_names)

    prep_wc = len(prep_raw.split())
    qa_wc = len(qa_raw.split())
    total_wc = prep_wc + qa_wc
    if not allow_short and total_wc < CLEAN_CFG.min_total_words:
        raise ValueError(
            f"逐字稿有效字數過短（{total_wc} 字 < {CLEAN_CFG.min_total_words} 字），無法可靠評分。"
        )

    return CleanedTranscript(
        prepared_raw=prep_raw,
        qa_raw=qa_raw,
        prepared_anon=prep_anon,
        qa_anon=qa_anon,
        prepared_word_count=prep_wc,
        qa_word_count=qa_wc,
        total_word_count=total_wc,
        qa_split_method=split_method,
        n_executives_masked=len(exec_names),
        n_analysts_masked=len(analyst_names),
        has_qa=qa_wc >= CLEAN_CFG.min_qa_words,
    )
