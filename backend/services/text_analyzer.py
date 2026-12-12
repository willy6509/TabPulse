import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

import pandas as pd

try:
    from langdetect import DetectorFactory, detect as _ld_detect

    DetectorFactory.seed = 0
except Exception:
    _ld_detect = None

try:
    from stop_words import get_stop_words as _get_stop_words
except Exception:
    _get_stop_words = None

FALLBACK_STOPWORDS: Set[str] = {
    # ID
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "atau", "juga", "tidak", "ada", "dalam", "sebagai",
    "karena", "oleh", "akan", "sudah", "bisa", "dapat", "lebih", "sangat",
    "mereka", "kita", "kami", "saya", "anda", "nya", "pun", "lagi", "serta",
    "namun", "tetapi", "bahwa", "agar", "saat", "ketika", "secara", "menjadi",
    # EN
    "the", "and", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "should",
    "can", "could", "to", "of", "in", "for", "on", "with", "at", "by",
    "from", "as", "into", "through", "after", "before", "between", "out",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "you", "your", "he", "his", "she", "her", "which", "who",
    "what", "when", "where", "why", "how", "not", "only", "more", "most",
    "some", "any", "all", "but", "if", "so", "than", "then", "there",
}

NOISE_PHRASES = (
    "skip to content",
    "cookie",
    "privacy policy",
    "terms of use",
    "all rights reserved",
    "sign in",
    "log in",
    "subscribe",
    "related articles",
    "article metrics",
    "download pdf",
    "keywords:",
    "kata kunci:",
    "author contributions",
    "conflicts of interest",
    "funding:",
    "acknowledgments:",
)

PROBLEM_CUES = (
    "limitation", "challenge", "however", "despite", "struggle",
    "lack", "gap", "bottleneck", "remains", "drawback", "issue",
)
BASELINE_CUES = (
    "compared to", "outperform", "baseline", "over ", "benchmark",
    "trade-off", "tradeoff", "faster", "more accurate", "state of the art",
)
LIMIT_CUES = (
    "only ", "limited to", "assumption", "future", "sensitive",
    "cannot", "require", "depends on", "trade-off", "tradeoff",
)
FINDING_CUES = (
    "achieved", "evaluated", "reported", "results show", "experiment",
    "benchmark", "accuracy", "precision", "fps", "latency",
)
INTERPRETATION_CUES = (
    "because", "due to", "enables", "allows", "reflects",
    "indicates", "by combining", "helps", "improves",
)
EXTRAPOLATION_CUES = (
    "future", "potential", "broader", "paving the way", "beyond",
    "in general", "across diverse", "will continue",
)

CAPTION_PREFIX_PATTERN = re.compile(
    r"^(?:figure|fig\.?|table|tab\.?|gambar|tabel)\s+\d+[\w.-]*\s*[:.]?\s*",
    re.IGNORECASE,
)
CITATION_BRACKET_PATTERN = re.compile(r"\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
YEAR_PATTERN = re.compile(r"\b(?:19\d{2}|20\d{2})\b")
NUMBER_TOKEN_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
REFERENCE_SECTION_PATTERN = re.compile(
    r"\b(?:references|bibliography|works cited|daftar pustaka)\b(?=\s+(?:\[?\d+\]?\.?\s+[A-Z]|1\.\s+[A-Z]))",
    re.IGNORECASE,
)


def clean_text(raw: str) -> str:
    return re.sub(r"\s+", " ", raw or "").strip()


def strip_citations(text: str) -> str:
    return re.sub(r"\s+", " ", CITATION_BRACKET_PATTERN.sub(" ", text or "")).strip()


def polish_sentence(sent: str) -> str:
    s = strip_citations(sent)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\[\s*\]", "", s)
    s = re.sub(r":\s*,", ":", s)
    s = re.sub(r",\s*,", ",", s)
    s = re.sub(r"\(\s*[,;:]\s*", "(", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def strip_trailing_references(text: str) -> str:
    match = REFERENCE_SECTION_PATTERN.search(text)
    if match and match.start() > len(text) * 0.45:
        return text[: match.start()].strip()
    return text


def detect_language_auto(text: str) -> str:
    sample = clean_text(text)[:2000]
    if len(sample) < 15:
        return "unknown"
    if _ld_detect is not None:
        try:
            return _ld_detect(sample)
        except Exception:
            pass

    tokens = re.findall(r"[a-z]{2,}", sample.lower())
    if not tokens:
        return "unknown"
    id_hits = sum(1 for t in tokens if t in {"yang", "dan", "dari", "untuk", "dengan", "pada", "adalah"})
    en_hits = sum(1 for t in tokens if t in {"the", "and", "of", "to", "in", "for", "with", "is", "are"})
    if en_hits > id_hits * 1.3:
        return "en"
    if id_hits > en_hits * 1.3:
        return "id"
    return "mixed"


def get_stopwords_for_lang(lang_code: str) -> Set[str]:
    stopwords: Set[str] = set(FALLBACK_STOPWORDS)
    langs_to_try = (
        [lang_code, "id", "en"]
        if lang_code not in ("id", "en", "unknown", "mixed")
        else ["id", "en"]
    )
    if _get_stop_words is not None:
        for code in langs_to_try:
            if not code or len(code) > 5:
                continue
            try:
                stopwords.update(w.lower() for w in _get_stop_words(code))
            except Exception:
                pass
    return stopwords


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 18]


def is_clean_sentence(sent: str) -> bool:
    stripped = polish_sentence(sent)
    low = stripped.lower()
    if len(low) < 40 or len(low) > 340:
        return False
    if any(phrase in low for phrase in NOISE_PHRASES):
        return False
    if CAPTION_PREFIX_PATTERN.match(stripped):
        return False
    words = low.split()
    if len(words) < 7:
        return False
    if not re.search(r"[.!?]$", stripped) and len(words) < 14:
        return False
    return True


def extract_top_keywords(text: str, lang_code: str = "unknown", top_k: int = 8) -> List[Dict[str, Any]]:
    body_text = polish_sentence(strip_trailing_references(text)) or text
    stopwords = get_stopwords_for_lang(lang_code)
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]{3,}", body_text.lower())
    filtered = [w for w in words if w not in stopwords and not w.isdigit()]
    if len(filtered) < 2:
        return []

    sentences = split_sentences(body_text) or [body_text]
    doc_count = max(1, len(sentences))
    tf_counts = Counter(filtered)
    total_terms = max(1, len(filtered))

    df_counts: Counter[str] = Counter()
    for sent in sentences:
        unique_tokens = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]{3,}", sent.lower()))
        for tok in unique_tokens:
            if tok in tf_counts:
                df_counts[tok] += 1

    scored: List[tuple[str, float]] = []
    for term, freq in tf_counts.items():
        tf = freq / total_terms
        df = max(1, df_counts.get(term, 1))
        idf = math.log((1 + doc_count) / (1 + df)) + 1.0
        repeat_boost = 1.0 + (0.15 * (freq - 1))
        scored.append((term, tf * idf * repeat_boost * 100.0))

    ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
    max_s = max([s for _, s in ranked], default=1.0) or 1.0

    return [
        {
            "term": term,
            "score": round(float(score), 3),
            "norm_pct": int(round((float(score) / max_s) * 100)),
        }
        for term, score in ranked
        if score > 0
    ]


def build_summary_bullets(
    sentences: List[str],
    keywords: List[Dict[str, Any]],
    max_bullets: int = 5,
) -> List[str]:
    candidates = [s for s in sentences if is_clean_sentence(s)]
    if not candidates:
        candidates = [s for s in sentences if not any(p in s.lower() for p in NOISE_PHRASES)]
    if not candidates:
        candidates = sentences
    if not candidates:
        return ["Page text is too short or dominated by non-text elements to summarize."]

    kw_weights: Dict[str, float] = {
        item["term"].lower(): float(item.get("norm_pct", 50)) / 100.0
        for item in keywords
    }

    total = len(candidates)
    scored_indices: List[tuple[int, float]] = []

    for idx, sent in enumerate(candidates):
        clean_sent = polish_sentence(sent)
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]{3,}", clean_sent.lower())
        if not tokens:
            continue

        kw_score = sum(kw_weights.get(tok, 0.0) for tok in tokens) / math.sqrt(len(tokens))

        pos_bonus = 0.0
        if idx < max(2, total // 6):
            pos_bonus += 0.35
        elif idx >= total - max(2, total // 8):
            pos_bonus += 0.25

        scored_indices.append((idx, kw_score + pos_bonus))

    if not scored_indices:
        return [polish_sentence(s) for s in candidates[:max_bullets]]

    top_picks = sorted(scored_indices, key=lambda x: x[1], reverse=True)[:max_bullets]
    ordered_indices = sorted(idx for idx, _ in top_picks)

    seen_norm: Set[str] = set()
    result: List[str] = []
    for i in ordered_indices:
        polished = polish_sentence(candidates[i])
        norm_key = re.sub(r"\W+", " ", polished.lower()).strip()
        if norm_key and norm_key not in seen_norm:
            seen_norm.add(norm_key)
            result.append(polished)
    return result


def extract_years_and_figures(text: str, sentences: List[str]) -> Dict[str, Any]:
    body_text = polish_sentence(strip_trailing_references(text)) or polish_sentence(text)
    years_counter = Counter(YEAR_PATTERN.findall(body_text))
    years_detected = [
        {"year": yr, "count": cnt}
        for yr, cnt in years_counter.most_common(10)
    ]

    all_nums = NUMBER_TOKEN_PATTERN.findall(body_text)
    non_year_nums = [n for n in all_nums if not YEAR_PATTERN.fullmatch(n)]
    num_counter = Counter(non_year_nums)
    key_figures = [
        {"value": val, "count": cnt}
        for val, cnt in num_counter.most_common(10)
    ]

    numeric_highlights: List[Dict[str, Any]] = []
    for idx, sent in enumerate(sentences, start=1):
        if not is_clean_sentence(sent):
            continue
        clean_sent = polish_sentence(sent)
        nums = NUMBER_TOKEN_PATTERN.findall(clean_sent)
        yrs = YEAR_PATTERN.findall(clean_sent)
        non_yrs = [n for n in nums if not YEAR_PATTERN.fullmatch(n)]
        if non_yrs or yrs:
            numeric_highlights.append(
                {
                    "sentence_no": idx,
                    "years": ", ".join(dict.fromkeys(yrs)) if yrs else "-",
                    "figures": ", ".join(dict.fromkeys(non_yrs[:6])) if non_yrs else "-",
                    "excerpt": clean_sent[:180],
                }
            )
        if len(numeric_highlights) >= 8:
            break

    return {
        "years_detected": years_detected,
        "key_figures": key_figures,
        "numeric_highlights": numeric_highlights,
    }


def _pick_matching_unique(
    sentences: List[str],
    cues: tuple[str, ...],
    used_norm: Set[str],
    limit: int = 2,
) -> List[str]:
    picked: List[str] = []
    for sent in sentences:
        if not is_clean_sentence(sent):
            continue
        clean_s = polish_sentence(sent)
        norm_key = re.sub(r"\W+", " ", clean_s.lower()).strip()
        if not norm_key or norm_key in used_norm:
            continue
        low = clean_s.lower()
        if any(c in low for c in cues):
            used_norm.add(norm_key)
            picked.append(clean_s[:220])
        if len(picked) >= limit:
            break
    return picked


def build_research_review(
    title: str,
    sentences: List[str],
    summary_bullets: List[str],
    used_norm: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    seen: Set[str] = used_norm if used_norm is not None else set()

    problems = _pick_matching_unique(sentences, PROBLEM_CUES, seen, limit=2)
    baselines = _pick_matching_unique(sentences, BASELINE_CUES, seen, limit=2)
    limits = _pick_matching_unique(sentences, LIMIT_CUES, seen, limit=2)

    findings = _pick_matching_unique(sentences, FINDING_CUES, seen, limit=2)
    interpretations = _pick_matching_unique(sentences, INTERPRETATION_CUES, seen, limit=2)
    extrapolations = _pick_matching_unique(sentences, EXTRAPOLATION_CUES, seen, limit=2)

    s1 = problems[0] if problems else (summary_bullets[0] if summary_bullets else title)
    s2 = (
        baselines[0]
        if baselines
        else (summary_bullets[1] if len(summary_bullets) > 1 else "The text presents a method or approach.")
    )
    s3 = (
        limits[0]
        if limits
        else "Verify baseline fairness, dataset/context scope, and assumptions before generalizing claims."
    )

    three_sentence_brief = [polish_sentence(s1)[:200], polish_sentence(s2)[:200], polish_sentence(s3)[:200]]

    critical_checklist = [
        "Alternative explanations: Could similar results come from data, preprocessing, or tuning rather than the claimed factor?",
        "Idea lineage: Which prior works does this extend, correct, or clash with?",
        "Specific unclear points: Separate unfamiliar terms, skipped technical steps, and actual logical gaps.",
        "Metric & limitation check: Are favorable metrics hiding missing measures, and are limitations merely generic rather than showing how conclusions shift?",
        "Citation check: Are citations used as a shield when the cited work only opines or studied a different context?",
    ]

    return {
        "problem_and_gap": problems,
        "baselines_and_comparisons": baselines,
        "boundaries_and_limitations": limits,
        "three_layers": {
            "findings": findings,
            "interpretation": interpretations,
            "extrapolation": extrapolations,
        },
        "three_sentence_brief": three_sentence_brief,
        "critical_checklist": critical_checklist,
        "scope_prompts": [
            "Operational definition",
            "Hidden assumptions",
            "Causal mechanism",
            "Unit of analysis & context",
        ],
    }


def analyze_page_text(url: str, title: str, raw_text: str) -> Dict[str, Any]:
    cleaned = clean_text(raw_text)
    body_for_summary = strip_trailing_references(cleaned) or cleaned
    sentences = split_sentences(body_for_summary)
    words = cleaned.split()
    numeric_tokens = NUMBER_TOKEN_PATTERN.findall(polish_sentence(body_for_summary))

    word_count = len(words)
    sentence_count = len(sentences)
    est_read_minutes = max(1, round(word_count / 200))
    lang_code = detect_language_auto(body_for_summary)

    top_keywords = extract_top_keywords(body_for_summary, lang_code=lang_code, top_k=8)
    summary_bullets = build_summary_bullets(sentences, top_keywords, max_bullets=5)
    num_insights = extract_years_and_figures(body_for_summary, sentences)

    used_norm: Set[str] = {
        re.sub(r"\W+", " ", b.lower()).strip() for b in summary_bullets if b
    }
    research_review = build_research_review(title, sentences, summary_bullets, used_norm=used_norm)

    clean_sents = [s for s in sentences if is_clean_sentence(s)] or sentences
    table_rows: List[Dict[str, Any]] = []
    for idx, sent in enumerate(clean_sents[:20], start=1):
        clean_sent = polish_sentence(sent)
        nums = NUMBER_TOKEN_PATTERN.findall(clean_sent)
        yrs = YEAR_PATTERN.findall(clean_sent)
        non_yrs = [n for n in nums if not YEAR_PATTERN.fullmatch(n)]
        table_rows.append(
            {
                "row": idx,
                "years": ", ".join(dict.fromkeys(yrs)) if yrs else "-",
                "numbers": ", ".join(dict.fromkeys(non_yrs[:5])) if non_yrs else "-",
                "excerpt": clean_sent[:180],
            }
        )

    df = pd.DataFrame(table_rows)
    csv_content = df.to_csv(index=False) if not df.empty else ""

    payload_out = {
        "mode": "page_text",
        "url": url,
        "title": title,
        "language": lang_code,
        "summary_bullets": summary_bullets,
        "years_detected": num_insights["years_detected"],
        "key_figures": num_insights["key_figures"],
        "numeric_highlights": num_insights["numeric_highlights"],
        "research_review": research_review,
        "metrics": {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "numeric_tokens_count": len(numeric_tokens),
            "est_read_minutes": est_read_minutes,
        },
        "top_keywords": top_keywords,
        "table_rows": table_rows,
        "csv_content": csv_content,
    }
    payload_out["json_content"] = json.dumps(payload_out, indent=2, ensure_ascii=False)
    return payload_out