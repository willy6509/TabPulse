import io
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

DOI_PATTERN = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)

USER_AGENT = "TabPulseResearchTriage/1.0 (mailto:research-triage@example.com)"


class DoiAccessError(Exception):
    def __init__(self, code: str, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.metadata = metadata or {}


def normalize_doi(raw_input: str) -> str:
    cleaned = (raw_input or "").strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    match = DOI_PATTERN.search(cleaned)
    if not match:
        raise DoiAccessError(
            "INVALID_DOI",
            "Format DOI tidak valid. Gunakan format seperti 10.3390/make5040083 atau tautan https://doi.org/...",
        )
    return match.group(1).rstrip(".,;)")


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inverted_index.items():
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
    text = main.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(pdf_bytes: bytes, max_pages: int = 25) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: List[str] = []
    for page in reader.pages[:max_pages]:
        page_txt = page.extract_text() or ""
        if page_txt.strip():
            chunks.append(page_txt)
    return re.sub(r"\s+", " ", "\n".join(chunks)).strip()


async def fetch_public_paper_by_doi(raw_doi: str) -> Dict[str, Any]:
    doi = normalize_doi(raw_doi)
    encoded_doi = quote(doi, safe="")
    openalex_url = f"https://api.openalex.org/works/https://doi.org/{encoded_doi}"

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
        oa_resp = await client.get(openalex_url)

        if oa_resp.status_code == 404:
            raise DoiAccessError(
                "DOI_NOT_FOUND",
                f"DOI '{doi}' tidak ditemukan di indeks publik OpenAlex. Pastikan DOI benar dan sudah terindeks.",
            )
        if oa_resp.status_code >= 400:
            raise DoiAccessError(
                "LOOKUP_FAILED",
                f"Gagal memeriksa metadata DOI (HTTP {oa_resp.status_code}). Coba lagi beberapa saat.",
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

        abstract_text = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))

        meta = {
            "doi": doi,
            "title": title,
            "year": pub_year,
            "venue": venue,
            "authors": authors,
            "oa_status": oa_status,
            "landing_url": landing_url,
            "pdf_url": pdf_url,
        }

        if not is_oa or oa_status == "closed":
            raise DoiAccessError(
                "CLOSED_ACCESS",
                (
                    f"Artikel ini berstatus CLOSED / PRIVATE (paywalled, status: {oa_status.upper()}). "
                    "TabPulse hanya memproses artikel Open Access / publik agar tidak melanggar akses berbayar. "
                    "Silakan gunakan DOI artikel yang berstatus Open Access (Gold/Green/Hybrid OA)."
                ),
                metadata=meta,
            )

        extracted_text = ""
        extraction_source = "abstract_only"

        # 1. Coba ambil PDF Open Access jika tersedia
        if pdf_url:
            try:
                pdf_resp = await client.get(
                    pdf_url,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"},
                )
                ctype = (pdf_resp.headers.get("content-type") or "").lower()
                if pdf_resp.status_code == 200 and (
                    "pdf" in ctype or pdf_resp.content[:4] == b"%PDF"
                ):
                    pdf_text = extract_text_from_pdf(pdf_resp.content)
                    if len(pdf_text) > 600:
                        extracted_text = pdf_text
                        extraction_source = "open_access_pdf"
            except Exception:
                pass

        # 2. Jika PDF gagal / diblokir, coba ambil HTML landing page Open Access
        if not extracted_text and landing_url:
            try:
                html_resp = await client.get(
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

        # 3. Fallback ke abstrak publik OpenAlex bila publisher memblokir full-text download
        if not extracted_text and len(abstract_text) > 80:
            extracted_text = f"{title}. Abstract: {abstract_text}"
            extraction_source = "openalex_public_abstract"

        if not extracted_text:
            raise DoiAccessError(
                "FULLTEXT_UNAVAILABLE",
                (
                    "Artikel tercatat Open Access, tetapi teks lengkap maupun abstraknya tidak dapat diakses "
                    "dari server penerbit (diblokir proteksi bot atau tidak tersedia). Coba DOI Open Access lainnya."
                ),
                metadata=meta,
            )

        return {
            "doi": doi,
            "url": landing_url,
            "title": title,
            "text": extracted_text,
            "extraction_source": extraction_source,
            "metadata": meta,
        }