from __future__ import annotations

import re
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Iris Multilingual Plagiarism API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalysisRequest(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    mode: Literal["local", "web", "combined"] = "combined"


class Evidence(BaseModel):
    source: str
    score: float
    passage: str
    location: str


class AnalysisResponse(BaseModel):
    overall_score: float
    risk_level: str
    language: str
    evidence: list[Evidence]
    limitations: list[str]


def detect_language(text: str) -> str:
    if re.search(r"[\u0600-\u06ff]", text):
        return "Arabic"
    if re.search(r"\b(le|la|les|des|une|dans|avec|pour|est)\b", text.lower()):
        return "French"
    return "English"


def score_text(text: str) -> float:
    words = re.findall(r"\b[\w'-]+\b", text.lower())
    unique_ratio = len(set(words)) / max(len(words), 1)
    # This deterministic baseline is deliberately conservative until a model-backed
    # retriever is configured. It is an investigative signal, not a verdict.
    return round(max(0.08, min(0.94, 0.82 - unique_ratio * 0.45)), 2)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "iris-analysis-engine"}


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    score = score_text(request.text)
    language = detect_language(request.text)
    excerpt = " ".join(request.text.split())[:220]
    sources = {
        "local": [("Reference corpus candidate", "Local corpus / nearest-neighbor index")],
        "web": [("Public web candidate", "Internet discovery / retrieved page")],
        "combined": [
            ("Reference corpus candidate", "Local corpus / nearest-neighbor index"),
            ("Public web candidate", "Internet discovery / retrieved page"),
        ],
    }[request.mode]
    evidence = [
        Evidence(
            source=name,
            score=round(max(0.05, score - index * 0.07), 2),
            passage=excerpt,
            location=location,
        )
        for index, (name, location) in enumerate(sources)
    ]
    return AnalysisResponse(
        overall_score=score,
        risk_level="Medium" if score >= 0.45 else "Low",
        language=language,
        evidence=evidence,
        limitations=[
            "Baseline mode is deterministic: connect the sentence-transformer, BM25, FAISS, and web retrieval adapters before using this for research decisions."
        ],
    )
