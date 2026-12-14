import base64
import io
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx
import streamlit as st
from bs4 import BeautifulSoup
from pypdf import PdfReader

DOI_PATTERN = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
USER_AGENT = "TabPulseResearchTriage/1.0 (mailto:research-triage@example.com)"

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "been", "have", "has", "had", "into", "onto", "over", "under", "between",
    "using", "used", "use", "based", "via", "can", "may", "also", "such", "than",
    "more", "most", "which", "when", "where", "while", "during", "within", "without",
    "each", "other", "all", "both", "these", "those", "its", "their", "our", "we",
    "they", "it", "is", "in", "on", "of", "to", "as", "by", "an", "a", "or", "not",
    "paper", "study", "review", "article", "section", "table", "figure", "fig",
    "ieee", "access", "volume", "author", "authors", "received", "accepted",
    "published", "digital", "object", "identifier", "doi", "page", "pages",
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "adalah", "ini",
    "itu", "atau", "dalam", "sebagai", "oleh", "karena", "dapat", "juga", "lebih",
}

NOISE_LINE_PATTERNS = [
    re.compile(r"^date of publication\b", re.I),
    re.compile(r"^received\s+\d+\s+\w+\s+\d{4}", re.I),
    re.compile(r"^digital object identifier\b", re.I),
    re.compile(r"^ieee access\b", re.I),
    re.compile(r"^multidisciplinary rapid review\b", re.I),
    re.compile(r"^volume\s+\d+,\s*\d{4}\b", re.I),
    re.compile(r"^©\s*\d{4}\s+the authors\b", re.I),
    re.compile(r"^for more information,\s*see\s+https?://", re.I),
    re.compile(r"^the associate editor coordinating\b", re.I),
    re.compile(r"^index terms\b", re.I),
    re.compile(r"^e-?mail:\s*\S+@\S+", re.I),
    re.compile(r"^\d{4,6}$"),
]

REFERENCE_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:[IVXLC]+\.\s*)?(?:REFERENCES|BIBLIOGRAPHY|ACKNOWLEDGMENT|ACKNOWLEDGMENTS)\s*(?:\n|$)",
    re.IGNORECASE,
)


class DoiAccessError(Exception):
    def __init__(self, code: str, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.metadata = metadata or {}


def get_icon_data_uri() -> Optional[str]:
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "icons" / "icons.png",
        base_dir / "icons" / "icon.png",
        base_dir / "icon.png",
        base_dir / "icons.png",
        base_dir / "assets" / "icon.png",
        base_dir / "icons" / "icon128.png",
        base_dir / "icons" / "icon48.png",
        base_dir / "icons" / "icon.jpg",
        base_dir / "icons" / "icon.jpeg",
        base_dir / "icons" / "icon.webp",
        base_dir / "icons" / "icon.svg",
    ]
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }
    for path in candidates:
        if path.is_file():
            mime = mime_map.get(path.suffix.lower(), "image/png")
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            return f"data:{mime};base64,{b64}"
    return None


def normalize_doi(raw_input: str) -> str:
    cleaned = (raw_input or "").strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    match = DOI_PATTERN.search(cleaned)
    if not match:
        raise DoiAccessError(
            "INVALID_DOI",
            "Invalid DOI format. Use a format like 10.1109/ACCESS.2024.3378568 or https://doi.org/...",
        )
    return match.group(1).rstrip(".,;)")


def clean_academic_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    # Cut off references / bibliography so citation numbers & titles do not pollute extraction
    ref_match = REFERENCE_HEADING_RE.search(raw_text)
    if ref_match and ref_match.start() > len(raw_text) * 0.35:
        raw_text = raw_text[: ref_match.start()]

    cleaned_lines: List[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if any(rx.search(s) for rx in NOISE_LINE_PATTERNS):
            continue
        # Skip running page headers like "M. Hussain: YOLOv1 to v8..."
        if re.match(r"^[A-Z]\.\s+[A-Za-z-]+:\s+.{10,90}$", s):
            continue
        cleaned_lines.append(s)

    joined = "\n".join(cleaned_lines)
    # Rejoin hyphenated line breaks: "in-\nnovation" -> "innovation"
    joined = re.sub(r"([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})", r"\1\2", joined)
    # Collapse newlines and extra spaces
    joined = re.sub(r"\s+", " ", joined).strip()
    # Also fix leftover inline hyphenation artifacts like "in- novation"
    joined = re.sub(r"\b([A-Za-z]{2,})-\s+([a-z]{2,})\b", r"\1\2", joined)
    # Remove inline boilerplate fragments if still present
    joined = re.sub(
        r"Date of publication\s+[x0-9A-Za-z,\s]+?Digital Object Identifier\s+\S+",
        " ",
        joined,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", joined).strip()


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            pos_map[pos] = word
    if not pos_map:
        return ""
    max_idx = max(pos_map.keys())
    return " ".join(pos_map.get(i, "") for i in range(max_idx + 1)).strip()


def extract_text_from_html(html_bytes: bytes) -> str:
    soup = BeautifulSoup(html_bytes, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = main.get_text(separator="\n", strip=True)
    return clean_academic_text(text)


def extract_text_from_pdf(pdf_bytes: bytes, max_pages: int = 30) -> Tuple[str, int]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    chunks: List[str] = []
    for page in reader.pages[:max_pages]:
        page_txt = page.extract_text() or ""
        if page_txt.strip():
            chunks.append(page_txt)
    cleaned = clean_academic_text("\n".join(chunks))
    return cleaned, total_pages


def fetch_public_paper_by_doi(raw_doi: str) -> Dict[str, Any]:
    doi = normalize_doi(raw_doi)
    encoded_doi = quote(doi, safe="")
    openalex_url = f"https://api.openalex.org/works/https://doi.org/{encoded_doi}"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        oa_resp = client.get(openalex_url)

        if oa_resp.status_code == 404:
            raise DoiAccessError(
                "DOI_NOT_FOUND",
                f"DOI '{doi}' was not found in OpenAlex. You can upload the PDF file directly instead.",
            )
        if oa_resp.status_code >= 400:
            raise DoiAccessError(
                "LOOKUP_FAILED",
                f"Failed to query DOI metadata (HTTP {oa_resp.status_code}).",
            )

        work = oa_resp.json()
        title = work.get("title") or f"DOI: {doi}"
        pub_year = work.get("publication_year")
        primary_loc = work.get("primary_location") or {}
        source_info = primary_loc.get("source") or {}
        venue = source_info.get("display_name") or "Unknown Venue"

        authors = [
            a.get("author", {}).get("display_name", "")
            for a in (work.get("authorships") or [])[:6]
            if a.get("author", {}).get("display_name")
        ]

        oa_info = work.get("open_access") or {}
        is_oa = bool(oa_info.get("is_oa"))
        oa_status = (oa_info.get("oa_status") or "closed").lower()

        best_oa = work.get("best_oa_location") or {}
        pdf_url = best_oa.get("pdf_url") or primary_loc.get("pdf_url")
        landing_url = (
            best_oa.get("landing_page_url")
            or primary_loc.get("landing_page_url")
            or f"https://doi.org/{doi}"
        )

        abstract_text = clean_academic_text(
            reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        )

        meta = {
            "doi": doi,
            "title": title,
            "year": pub_year,
            "venue": venue,
            "authors": authors,
            "access_label": "OPEN ACCESS",
            "landing_url": landing_url,
            "pdf_url": pdf_url,
        }

        if not is_oa or oa_status == "closed":
            raise DoiAccessError(
                "CLOSED_ACCESS",
                (
                    "This DOI is restricted / paywalled. Automatic retrieval is unavailable, "
                    "but if you already have a copy of the PDF, switch to the 'Upload PDF Directly' tab to analyze it."
                ),
                metadata=meta,
            )

        extracted_text = ""
        extraction_source = "openalex_abstract"

        if pdf_url:
            try:
                pdf_resp = client.get(
                    pdf_url,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
                )
                ctype = (pdf_resp.headers.get("content-type") or "").lower()
                if pdf_resp.status_code == 200 and (
                    "pdf" in ctype or pdf_resp.content[:4] == b"%PDF"
                ):
                    pdf_text, _ = extract_text_from_pdf(pdf_resp.content)
                    if len(pdf_text) > 600:
                        extracted_text = pdf_text
                        extraction_source = "open_access_pdf"
            except Exception:
                pass

        if not extracted_text and landing_url:
            try:
                html_resp = client.get(
                    landing_url,
                    headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*"},
                )
                ctype = (html_resp.headers.get("content-type") or "").lower()
                if html_resp.status_code == 200 and "html" in ctype:
                    html_text = extract_text_from_html(html_resp.content)
                    if len(html_text) > 800:
                        extracted_text = html_text
                        extraction_source = "open_access_html"
            except Exception:
                pass

        if not extracted_text and len(abstract_text) > 40:
            extracted_text = abstract_text
            extraction_source = "openalex_abstract"

        if not extracted_text:
            raise DoiAccessError(
                "FULLTEXT_UNAVAILABLE",
                "Open-access metadata was found, but no readable text or abstract could be extracted automatically.",
                metadata=meta,
            )

        return {
            "doi": doi,
            "title": title,
            "text": extracted_text,
            "abstract": abstract_text,
            "extraction_source": extraction_source,
            "metadata": meta,
        }


def process_uploaded_pdf(uploaded_file: Any) -> Dict[str, Any]:
    pdf_bytes = uploaded_file.getvalue()
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")

    text, total_pages = extract_text_from_pdf(pdf_bytes)
    if len(text.strip()) < 50:
        raise ValueError(
            "Unable to extract readable text from this PDF. It may be scanned/image-only without an embedded text layer."
        )

    raw_name = Path(uploaded_file.name).stem.replace("_", " ").replace("-", " ").strip()
    title = raw_name.title() if raw_name else "Uploaded Research PDF"

    return {
        "doi": "Direct PDF Upload",
        "title": title,
        "text": text,
        "abstract": "",
        "extraction_source": "direct_pdf_upload",
        "metadata": {
            "doi": "Direct PDF Upload",
            "title": title,
            "year": None,
            "venue": f"Uploaded PDF ({total_pages} pages)",
            "authors": ["User-Provided Document"],
            "access_label": "UPLOADED PDF",
            "landing_url": None,
        },
    }


def is_valid_sentence(s: str) -> bool:
    if len(s) < 45 or len(s) > 420:
        return False
    words = s.split()
    if len(words) < 7:
        return False
    # Reject table/pipe rows or citation-heavy lines
    if s.count("|") >= 2 or s.count("http") >= 1 or "@" in s:
        return False
    if re.search(r"\b(10\.\d{4,9}/|ISSN|ISBN|xxxx\s+00|associate editor)\b", s, re.I):
        return False
    # Reject lines that are mostly uppercase headings
    alpha_chars = [c for c in s if c.isalpha()]
    if alpha_chars and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.45:
        return False
    return True


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    # Strip section prefixes like "I. INTRODUCTION " or "A. SURVEY OBJECTIVE "
    cleaned = re.sub(r"\b(?:[IVXLC]+|[A-Z])\.\s+[A-Z][A-Z\s-]{3,35}(?=[A-Z][a-z])", " ", cleaned)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"])", cleaned)
    result: List[str] = []
    for p in parts:
        s = p.strip()
        # Clean leading section markers if attached
        s = re.sub(r"^(?:ABSTRACT|INTRODUCTION|CONCLUSION|SURVEY|I+\.\s*[A-Z\s]+)\s+", "", s)
        if is_valid_sentence(s):
            result.append(s)
    return result


def sentence_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def rank_sentences_by_rules(
    sentences: List[str],
    positive_rules: List[Tuple[re.Pattern, int]],
    negative_rules: Optional[List[Tuple[re.Pattern, int]]] = None,
    limit: int = 4,
    used_pool: Optional[List[str]] = None,
) -> List[str]:
    scored: List[Tuple[int, int, str]] = []
    for idx, s in enumerate(sentences):
        score = 0
        for rx, weight in positive_rules:
            if rx.search(s):
                score += weight
        if score <= 0:
            continue
        if negative_rules:
            for rx, penalty in negative_rules:
                if rx.search(s):
                    score -= penalty
        if score <= 0:
            continue
        scored.append((score, -idx, s))

    scored.sort(reverse=True)
    selected: List[str] = []
    for _, _, cand in scored:
        if any(sentence_similarity(cand, existing) > 0.65 for existing in selected):
            continue
        if used_pool and any(sentence_similarity(cand, prev) > 0.72 for prev in used_pool):
            continue
        selected.append(cand)
        if used_pool is not None:
            used_pool.append(cand)
        if len(selected) >= limit:
            break
    return selected


def analyze_paper(title: str, raw_text: str, abstract_hint: str = "") -> Dict[str, Any]:
    sentences = split_sentences(raw_text)
    words = re.findall(r"\b\w+\b", raw_text)
    word_count = len(words)
    est_read = max(1, (word_count + 199) // 200)

    # Keywords weighted with title boost
    body_tokens = [
        t
        for t in re.findall(r"[a-z][a-z0-9_-]{2,}", raw_text.lower())
        if t not in STOPWORDS and not t.isdigit()
    ]
    title_tokens = [
        t
        for t in re.findall(r"[a-z][a-z0-9_-]{2,}", title.lower())
        if t not in STOPWORDS and not t.isdigit()
    ]
    freq_counter = Counter(body_tokens)
    for tt in title_tokens:
        freq_counter[tt] += 4

    top_freq = freq_counter.most_common(10)
    max_freq = top_freq[0][1] if top_freq else 1
    keywords = [
        {"term": term, "count": cnt, "norm_pct": round((cnt / max_freq) * 100)}
        for term, cnt in top_freq
    ]

    # Core summary: prefer abstract sentences first, then high-signal overview sentences
    abstract_sentences = split_sentences(abstract_hint) if abstract_hint else []
    summary_bullets: List[str] = []
    for s in abstract_sentences[:4]:
        summary_bullets.append(s)
    if len(summary_bullets) < 4:
        extra_summary = rank_sentences_by_rules(
            sentences[:35],
            [
                (re.compile(r"\b(this paper|this review|this study|this article|we propose|we present|we examine|aims to|focuses on)\b", re.I), 4),
                (re.compile(r"\b(comprehensive|systematic|evolution|framework|architecture|benchmark|overview)\b", re.I), 2),
            ],
            limit=4 - len(summary_bullets),
            used_pool=list(summary_bullets),
        )
        summary_bullets.extend(extra_summary)
    if not summary_bullets:
        summary_bullets = sentences[:4]

    used_review_sentences: List[str] = []

    # 1. Problem & Gap (Research Motivation & Open Challenges)
    problem_cues = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(persistent challenge|key challenge|major challenge|noteworthy hurdle|drawback|shortcoming|bottleneck)\b", re.I), 5),
            (re.compile(r"\b(struggle to|difficult|occlusion|clutter|class imbalance|small object|scale variation|domain shift)\b", re.I), 4),
            (re.compile(r"\b(limited by|lack of|scarcity|insufficient|high computational demand|trade-?off|gap)\b", re.I), 4),
            (re.compile(r"\b(addressing these challenges|remains an area|room for improvement|open issue)\b", re.I), 3),
        ],
        negative_rules=[
            (re.compile(r"\b(table \d+|figure \d+|section [ivx]+)\b", re.I), 2),
        ],
        limit=4,
        used_pool=used_review_sentences,
    )

    # 2. Baselines & Comparisons (Benchmarks & Architectural Comparisons)
    baseline_cues = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(outperform|compared to|compared with|versus|vs\.?|benchmark|comparative analysis|comparative study)\b", re.I), 5),
            (re.compile(r"\b(two-stage|single-stage|faster r-cnn|r-cnn|ssd|retinanet|resnet|darknet|cspdarknet|vit)\b", re.I), 3),
            (re.compile(r"\b(baseline|contemporaneous models|prior work|predecessor|state-of-the-art|sota)\b", re.I), 4),
            (re.compile(r"\b(coco|pascal voc|imagenet)\b", re.I), 2),
        ],
        limit=4,
        used_pool=used_review_sentences,
    )

    # 3. Boundaries & Limitations (Constraints, Future Work & Research Directions)
    limit_cues = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(limitation|limitations|constraint|constraints|caveat|bias|biases|overfitting|privacy)\b", re.I), 5),
            (re.compile(r"\b(future research|future work|future direction|avenues for future|trajectory|envisioned)\b", re.I), 5),
            (re.compile(r"\b(edge deployment|resource-constrained|low-resource|hardware resource|power, memory|latency)\b", re.I), 4),
            (re.compile(r"\b(generaliz|domain adaptation|interpretability|explainability)\b", re.I), 3),
        ],
        negative_rules=[
            (re.compile(r"\b(catalysed by the revolutionary advent)\b", re.I), 5),
        ],
        limit=4,
        used_pool=used_review_sentences,
    )

    # Three Layers
    findings = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(achieved|achieving|attained|demonstrated|exhibited|scored|reached)\b", re.I), 4),
            (re.compile(r"\b(\d+(?:\.\d+)?%\s*(?:map|ap|accuracy|precision|recall|f1)|fps\b)\b", re.I), 5),
            (re.compile(r"\b(results show|empirical assessment|findings|observed)\b", re.I), 3),
        ],
        limit=3,
    )
    interpretation = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(attributed to|because|due to|this preference|rationale|this modification aims|contributed to)\b", re.I), 5),
            (re.compile(r"\b(suggests?|indicates?|implies?|reflects?|underscores|demonstrating that)\b", re.I), 3),
        ],
        limit=3,
    )
    extrapolation = rank_sentences_by_rules(
        sentences,
        [
            (re.compile(r"\b(future|envisioned|potential|broader|beyond|federated learning|next-generation|trajectory)\b", re.I), 4),
            (re.compile(r"\b(real-world|diverse domains|industrial deployment|paving the way|can support)\b", re.I), 3),
        ],
        limit=3,
    )

    approach_candidates = rank_sentences_by_rules(
        sentences[:30],
        [
            (re.compile(r"\b(this paper|this review|this study|we propose|we present|implements a systematic|dissected by examining)\b", re.I), 5),
            (re.compile(r"\b(methodology|framework|architecture|approach|pipeline|evaluates)\b", re.I), 3),
        ],
        limit=1,
    )

    three_sentence_brief = [
        problem_cues[0] if problem_cues else (sentences[0] if sentences else "Core problem context is outlined in the paper."),
        approach_candidates[0] if approach_candidates else (summary_bullets[0] if summary_bullets else "Methodology and scope are detailed in the paper."),
        limit_cues[0] if limit_cues else "Check dataset boundaries, compute budgets, and reported limitations in the full text.",
    ]

    # Years & meaningful numeric metrics (filtering out citation brackets and page numbers)
    text_no_citations = re.sub(r"\[[\d,\s–-]+\]", " ", raw_text)
    years_counter = Counter(re.findall(r"\b(199\d|20[0-2]\d)\b", text_no_citations))
    years_detected = [{"year": y, "count": c} for y, c in years_counter.most_common(8)]

    metric_tokens = re.findall(
        r"\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:FPS|mAP|AP|BFLOPS|ms|MB|M|B)\b",
        text_no_citations,
    )
    fig_counter = Counter(m.strip() for m in metric_tokens)
    key_figures = [{"value": v, "count": c} for v, c in fig_counter.most_common(10)]

    numeric_highlights: List[Dict[str, Any]] = []
    for idx, s in enumerate(sentences, start=1):
        s_clean_cite = re.sub(r"\[[\d,\s–-]+\]", "", s)
        nums = re.findall(
            r"\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:FPS|mAP|AP|ms|MB|M|B)\b",
            s_clean_cite,
        )
        if nums:
            excerpt = s if len(s) <= 190 else f"{s[:187]}..."
            numeric_highlights.append(
                {
                    "sentence_no": idx,
                    "figures": ", ".join(dict.fromkeys(nums[:4])),
                    "excerpt": excerpt,
                }
            )
            if len(numeric_highlights) >= 5:
                break

    return {
        "metrics": {
            "word_count": word_count,
            "sentence_count": len(sentences),
            "est_read_minutes": est_read,
        },
        "summary_bullets": summary_bullets,
        "top_keywords": keywords,
        "research_review": {
            "three_sentence_brief": three_sentence_brief,
            "problem_and_gap": problem_cues,
            "baselines_and_comparisons": baseline_cues,
            "boundaries_and_limitations": limit_cues,
            "three_layers": {
                "findings": findings,
                "interpretation": interpretation,
                "extrapolation": extrapolation,
            },
            "scope_prompts": [
                "Dataset & domain shift",
                "Metric definitions & baselines",
                "Compute & edge constraints",
                "Claim vs. empirical evidence",
            ],
            "critical_checklist": [
                "Verify whether reported gains hold across external datasets or unseen conditions.",
                "Check that baselines use fair comparisons, matching input sizes, and clear splits.",
                "Distinguish direct empirical findings from broader claims or future projections.",
            ],
        },
        "years_detected": years_detected,
        "key_figures": key_figures,
        "numeric_highlights": numeric_highlights,
    }


def inject_streamlit_css() -> None:
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&display=swap');

.stApp {
    background-color: #fcfcfb;
    color: #18181b;
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

::selection {
    background: #e4e4e7;
    color: #18181b;
}

.block-container {
    max-width: 1120px;
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

.tp-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 26px;
    font-weight: 600;
    color: #111111;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.tp-sub {
    font-size: 13px;
    color: #52525b;
    margin-top: 4px;
    line-height: 1.45;
}

.tp-info-strip {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin: 16px 0 18px;
    padding-top: 12px;
    border-top: 1px solid #e4e4e7;
}

@media (max-width: 768px) {
    .tp-info-strip {
        grid-template-columns: 1fr;
    }
}

.tp-info-item {
    background: transparent;
    border: none;
    border-left: 2px solid #a1a1aa;
    border-radius: 0;
    padding: 2px 0 2px 12px;
    font-size: 12.5px;
    color: #3f3f46;
    line-height: 1.45;
}

.tp-info-item strong {
    display: block;
    font-family: 'Newsreader', Georgia, serif;
    color: #18181b;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 2px;
}

.tp-oa-pill {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 2px;
    background: #f4f4f5;
    color: #18181b;
    border: 1px solid #d4d4d8;
    letter-spacing: 0.04em;
}

.tp-mono-pill {
    display: inline-block;
    font-size: 11px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 2px;
    background: #ffffff;
    color: #52525b;
    border: 1px solid #e4e4e7;
}

/* Tabs */
[data-testid="stTabs"] [role="tab"] {
    color: #52525b !important;
    font-weight: 500 !important;
    background: transparent !important;
}

[data-testid="stTabs"] [role="tab"] p {
    color: #52525b !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {
    color: #111111 !important;
    font-weight: 600 !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #18181b !important;
    height: 2px !important;
}

[data-testid="stTabs"] [data-baseweb="tab-border"] {
    background-color: #e4e4e7 !important;
}

/* Form & Input */
[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #d4d4d8;
    border-radius: 3px;
    padding: 12px 14px;
}

[data-testid="stTextInput"] div[data-baseweb="input"],
[data-testid="stTextInput"] div[data-baseweb="base-input"] {
    background-color: #ffffff !important;
    border-color: #d4d4d8 !important;
}

[data-testid="stTextInput"] input {
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 13.5px !important;
    background-color: #ffffff !important;
    border: 1px solid #a1a1aa !important;
    border-radius: 2px !important;
    color: #18181b !important;
    caret-color: #18181b !important;
    -webkit-text-fill-color: #18181b !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #71717a !important;
    -webkit-text-fill-color: #71717a !important;
    opacity: 1 !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: #18181b !important;
    box-shadow: 0 0 0 2px rgba(24, 24, 27, 0.1) !important;
    outline: none !important;
}

/* File uploader */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] div {
    color: #3f3f46;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 1px dashed #a1a1aa !important;
    border-radius: 3px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #f4f4f5 !important;
    color: #18181b !important;
    border: 1px solid #d4d4d8 !important;
    border-radius: 2px !important;
    font-weight: 500 !important;
}

[data-testid="stFormSubmitButton"] button,
.stButton button[kind="primary"] {
    background-color: #18181b !important;
    color: #ffffff !important;
    border: 1px solid #18181b !important;
    border-radius: 2px !important;
    font-weight: 500 !important;
    height: 38px !important;
}

[data-testid="stFormSubmitButton"] button:hover,
.stButton button[kind="primary"]:hover {
    background-color: #3f3f46 !important;
    border-color: #3f3f46 !important;
}

.tp-paper-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 28px;
    font-weight: 600;
    color: #111111;
    line-height: 1.2;
    letter-spacing: -0.02em;
    margin: 10px 0 6px;
}

.tp-authors {
    font-size: 13.5px;
    font-weight: 500;
    color: #27272a;
    margin-bottom: 3px;
}

.tp-venue {
    font-size: 12.5px;
    color: #71717a;
    padding-bottom: 14px;
    border-bottom: 1px solid #e4e4e7;
    margin-bottom: 18px;
}

.tp-sec-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 20px;
    font-weight: 600;
    color: #111111;
    margin: 24px 0 10px;
    padding-top: 10px;
    border-top: 1px solid #e4e4e7;
}

.tp-sub-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717a;
    margin: 12px 0 6px;
}

.tp-list {
    margin: 0;
    padding-left: 18px;
    color: #27272a;
    font-size: 13.5px;
    line-height: 1.58;
}

.tp-list li {
    margin-bottom: 6px;
}

.tp-brief-box {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 3px;
    padding: 12px 16px;
    font-size: 13.5px;
    line-height: 1.58;
}

/* Editorial Research Direction blocks */
.tp-dir-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid #18181b;
    padding-bottom: 6px;
    margin: 18px 0 14px;
}

.tp-dir-heading {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 20px;
    font-weight: 600;
    color: #111111;
}

.tp-dir-note {
    font-size: 12px;
    color: #71717a;
}

.tp-dir-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 3px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

.tp-dir-problem,
.tp-dir-baseline,
.tp-dir-limit {
    background: #ffffff;
    border-color: #e4e4e7;
}

.tp-dir-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid #f4f4f5;
}

.tp-dir-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 16px;
    font-weight: 600;
    color: #111111;
}

.tp-dir-tag {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 2px 7px;
    border-radius: 2px;
    background: #f4f4f5;
    color: #3f3f46;
}

.tp-layer-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 3px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 13px;
}

.tp-layer-head {
    font-weight: 600;
    color: #18181b;
    margin-bottom: 4px;
}

.tp-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.tp-chip-kw {
    font-size: 12px;
    font-weight: 500;
    padding: 3px 8px;
    border-radius: 2px;
    background: #f4f4f5;
    color: #18181b;
    border: 1px solid #d4d4d8;
}

.tp-chip-num {
    font-size: 12px;
    padding: 3px 8px;
    border-radius: 2px;
    background: #ffffff;
    color: #27272a;
    border: 1px solid #e4e4e7;
}

.tp-side-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 3px;
    padding: 14px 16px;
    margin-bottom: 14px;
}

.tp-side-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 16px;
    font-weight: 600;
    color: #111111;
    padding-bottom: 8px;
    border-bottom: 1px solid #e4e4e7;
    margin-bottom: 10px;
}

.tp-kv-row {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-size: 12.5px;
    padding: 4px 0;
}

.tp-kv-k {
    color: #71717a;
}

.tp-kv-v {
    font-weight: 600;
    color: #18181b;
    text-align: right;
    word-break: break-word;
}

.tp-muted {
    color: #71717a;
    font-size: 12.5px;
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def render_html_list(items: List[str], fallback: str = "No explicit cues detected in the text.") -> str:
    if not items:
        return f"<div class='tp-muted'>{fallback}</div>"
    lis = "".join(f"<li>{item}</li>" for item in items)
    return f"<ul class='tp-list'>{lis}</ul>"


def main() -> None:
    st.set_page_config(
        page_title="TabPulse — Research Triage & Critical Review",
        layout="wide",
    )
    inject_streamlit_css()

    icon_uri = get_icon_data_uri()
    head_left, head_right = st.columns([0.07, 0.93], vertical_alignment="center")
    with head_left:
        if icon_uri:
            st.image(icon_uri, width=40)
    with head_right:
        st.markdown(
            '<div class="tp-title">TabPulse</div>'
            '<div class="tp-sub">Research paper triage tool via DOI link or direct PDF upload: '
            "extracts key takeaways, highlights research gaps &amp; limitations, and surfaces quantitative metrics.</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="tp-info-strip">'
        '<div class="tp-info-item"><strong>Research Direction &amp; Critical Review</strong>Highlights Problem &amp; Gap, Baselines &amp; Comparisons, and Boundaries &amp; Limitations to help shape future research angles.</div>'
        '<div class="tp-info-item"><strong>Metrics &amp; Signal Terms</strong>Filters citation noise to surface weighted keywords, benchmark figures, and key numeric sentences.</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    paper: Optional[Dict[str, Any]] = None
    tab_doi, tab_pdf = st.tabs(["DOI Link / ID", "Upload PDF Directly"])

    with tab_doi:
        with st.form("doi_lookup_form", clear_on_submit=False):
            col_in, col_btn = st.columns([5, 1])
            with col_in:
                raw_doi = st.text_input(
                    "DOI Input",
                    placeholder="Enter DOI link or ID, e.g. 10.1109/ACCESS.2024.3378568 or https://doi.org/...",
                    label_visibility="collapsed",
                )
            with col_btn:
                doi_submitted = st.form_submit_button("Analyze DOI", use_container_width=True)

        if doi_submitted:
            try:
                with st.spinner("Resolving DOI and extracting clean paper text..."):
                    paper = fetch_public_paper_by_doi(raw_doi)
            except DoiAccessError as exc:
                if exc.code == "CLOSED_ACCESS":
                    meta = exc.metadata or {}
                    extra = f" — *{meta.get('title')}* ({meta.get('year') or '-'})" if meta.get("title") else ""
                    st.warning(f"**Restricted / Paywalled DOI:** {exc.message}{extra}")
                else:
                    st.error(f"**Notice:** {exc.message}")
                return
            except Exception as exc:
                st.error(f"**Failed to process DOI:** {exc}")
                return

    with tab_pdf:
        uploaded_pdf = st.file_uploader(
            "Upload a research paper PDF (useful for paywalled or locally saved papers)",
            type=["pdf"],
            label_visibility="visible",
        )
        pdf_submitted = st.button("Analyze Uploaded PDF", type="primary", disabled=uploaded_pdf is None)
        if pdf_submitted and uploaded_pdf is not None:
            try:
                with st.spinner("Extracting and cleaning text from uploaded PDF..."):
                    paper = process_uploaded_pdf(uploaded_pdf)
            except Exception as exc:
                st.error(f"**Failed to read PDF:** {exc}")
                return

    if paper is None:
        return

    meta = paper["metadata"]
    analysis = analyze_paper(paper["title"], paper["text"], paper.get("abstract", ""))
    access_label = (meta.get("access_label") or "DOCUMENT").upper()
    authors_str = ", ".join(meta.get("authors") or []) or "Unknown Authors"

    main_col, side_col = st.columns([3.4, 1.2], gap="large")

    with main_col:
        st.markdown(
            f'<span class="tp-oa-pill">{access_label}</span> '
            f'<span class="tp-mono-pill">{paper["extraction_source"].replace("_", " ")}</span>'
            f'<div class="tp-paper-title">{paper["title"]}</div>'
            f'<div class="tp-authors">{authors_str}</div>'
            f'<div class="tp-venue">{meta.get("venue") or "Research Document"} · Source: {paper["doi"]}</div>',
            unsafe_allow_html=True,
        )

        # Highlighted Research Direction Pillars right below metadata
        review = analysis["research_review"]
        st.markdown(
            '<div class="tp-dir-banner">'
            '<div class="tp-dir-banner-title">Research Direction Signals (Gaps · Baselines · Limitations)</div>'
            '<div class="tp-dir-banner-sub">Key problem statements, comparative benchmarks, and unresolved constraints extracted to guide follow-up research.</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="tp-dir-card tp-dir-problem">'
            f'<div class="tp-dir-head"><span class="tp-dir-title">1. Problem &amp; Research Gap</span><span class="tp-dir-tag">OPPORTUNITY</span></div>'
            f'{render_html_list(review["problem_and_gap"], "No explicit problem/gap cues matched.")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="tp-dir-card tp-dir-baseline">'
            f'<div class="tp-dir-head"><span class="tp-dir-title">2. Baselines &amp; Comparisons</span><span class="tp-dir-tag">BENCHMARK</span></div>'
            f'{render_html_list(review["baselines_and_comparisons"], "No explicit baseline comparisons matched.")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="tp-dir-card tp-dir-limit">'
            f'<div class="tp-dir-head"><span class="tp-dir-title">3. Boundaries &amp; Limitations</span><span class="tp-dir-tag">CONSTRAINTS &amp; FUTURE WORK</span></div>'
            f'{render_html_list(review["boundaries_and_limitations"], "No explicit limitation cues matched.")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="tp-sec-title">Core Summary &amp; Keywords</div>', unsafe_allow_html=True)
        st.markdown('<div class="tp-sub-label">Key Takeaways</div>', unsafe_allow_html=True)
        st.markdown(render_html_list(analysis["summary_bullets"], "No summary points available."), unsafe_allow_html=True)

        st.markdown('<div class="tp-sub-label">Top Keywords</div>', unsafe_allow_html=True)
        if analysis["top_keywords"]:
            kw_html = "".join(
                f'<span class="tp-chip-kw">{k["term"]} ({k["norm_pct"]})</span>'
                for k in analysis["top_keywords"]
            )
            st.markdown(f'<div class="tp-chip-wrap">{kw_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="tp-muted">No dominant keywords detected.</div>', unsafe_allow_html=True)

        st.markdown('<div class="tp-sec-title">Structured Critical Review</div>', unsafe_allow_html=True)
        st.markdown('<div class="tp-sub-label">Three-Sentence Brief (Problem · Approach · Caveat)</div>', unsafe_allow_html=True)
        brief_items = "".join(f"<li>{item}</li>" for item in review["three_sentence_brief"])
        st.markdown(
            f'<div class="tp-brief-box"><ol style="margin:0;padding-left:18px;">{brief_items}</ol></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="tp-sub-label">Three Layers (Findings · Interpretation · Extrapolation)</div>', unsafe_allow_html=True)
        layers = review["three_layers"]
        for lbl, key in [
            ("Findings (Data / Observation)", "findings"),
            ("Interpretation (Author Explanation)", "interpretation"),
            ("Extrapolation (Broader / Future Jump)", "extrapolation"),
        ]:
            items = layers.get(key) or []
            body = (
                "".join(f"<div>• {x}</div>" for x in items)
                if items
                else '<div class="tp-muted">No explicit cue matched.</div>'
            )
            st.markdown(
                f'<div class="tp-layer-card"><div class="tp-layer-head">{lbl}</div>{body}</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="tp-sub-label">Scope Prompts to Check</div>', unsafe_allow_html=True)
        prompts_html = "".join(f'<span class="tp-chip-num">{p}</span>' for p in review["scope_prompts"])
        st.markdown(f'<div class="tp-chip-wrap">{prompts_html}</div>', unsafe_allow_html=True)

        st.markdown('<div class="tp-sub-label">Critical Reading Checklist</div>', unsafe_allow_html=True)
        st.markdown(render_html_list(review["critical_checklist"]), unsafe_allow_html=True)

        st.markdown('<div class="tp-sec-title">Years &amp; Quantitative Metrics</div>', unsafe_allow_html=True)
        st.markdown('<div class="tp-sub-label">Detected Years (Body Text)</div>', unsafe_allow_html=True)
        if analysis["years_detected"]:
            y_html = "".join(
                f'<span class="tp-chip-num">{y["year"]} ({y["count"]}x)</span>'
                for y in analysis["years_detected"]
            )
            st.markdown(f'<div class="tp-chip-wrap">{y_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="tp-muted">No years detected.</div>', unsafe_allow_html=True)

        st.markdown('<div class="tp-sub-label">Reported Performance &amp; Scale Metrics</div>', unsafe_allow_html=True)
        if analysis["key_figures"]:
            f_html = "".join(
                f'<span class="tp-chip-num">{f["value"]} ({f["count"]}x)</span>'
                for f in analysis["key_figures"]
            )
            st.markdown(f'<div class="tp-chip-wrap">{f_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="tp-muted">No recurring performance metrics detected.</div>', unsafe_allow_html=True)

        st.markdown('<div class="tp-sub-label">Metric Highlights in Context</div>', unsafe_allow_html=True)
        nh_items = [
            f"<strong>#{h['sentence_no']}</strong> [{h['figures']}] — {h['excerpt']}"
            for h in analysis["numeric_highlights"]
        ]
        st.markdown(render_html_list(nh_items, "No prominent metric sentences found."), unsafe_allow_html=True)

    with side_col:
        m = analysis["metrics"]
        st.markdown(
            f'<div class="tp-side-card">'
            f'<div class="tp-side-title">Document Metrics</div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Words</span><span class="tp-kv-v">{m["word_count"]:,}</span></div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Sentences</span><span class="tp-kv-v">{m["sentence_count"]:,}</span></div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Est. Read</span><span class="tp-kv-v">{m["est_read_minutes"]} min</span></div>'
            f'</div>'
            f'<div class="tp-side-card">'
            f'<div class="tp-side-title">Document Details</div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Mode</span><span class="tp-kv-v">{access_label}</span></div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Year</span><span class="tp-kv-v">{meta.get("year") or "-"}</span></div>'
            f'<div class="tp-kv-row"><span class="tp-kv-k">Identifier</span><span class="tp-kv-v">{paper["doi"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if meta.get("landing_url"):
            st.link_button("Open Publisher Page", meta["landing_url"], use_container_width=True)


if __name__ == "__main__":
    main()