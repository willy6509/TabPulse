from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.doi_fetcher import DoiAccessError, fetch_public_paper_by_doi
from services.text_analyzer import analyze_page_text

app = FastAPI(title="TabPulse Web API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DoiRequest(BaseModel):
    doi: str = Field(..., min_length=4, description="DOI string or doi.org URL")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "TabPulse Web API"}


@app.post("/api/analyze-doi")
async def analyze_doi(payload: DoiRequest) -> dict:
    try:
        paper = await fetch_public_paper_by_doi(payload.doi)
    except DoiAccessError as exc:
        status_code = 403 if exc.code == "CLOSED_ACCESS" else 422
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": exc.message,
                "metadata": exc.metadata,
            },
        )

    analysis = analyze_page_text(
        url=paper["url"],
        title=paper["title"],
        raw_text=paper["text"],
    )
    analysis["doi"] = paper["doi"]
    analysis["extraction_source"] = paper["extraction_source"]
    analysis["paper_metadata"] = paper["metadata"]
    return analysis