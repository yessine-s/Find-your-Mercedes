"""HTTP API for the Mercedes-Benz RAG chatbot.

Run from the project root after setting GEMINI_API_KEY:
    python -m uvicorn backend.api:app --reload

The browser sends chat messages here. The Gemini key stays in this server
process and is never returned to the frontend.
"""

from __future__ import annotations

import os
import json
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .rag_system import MercedesRAG


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "sectionn.json"
DATA_PATH = Path(os.getenv("RAG_DATA_PATH", DEFAULT_DATA_PATH))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start HTTP immediately. The catalogue only needs JSON; defer the costly
    # embedding model initialization until the first chat request.
    app.state.rag = None
    app.state.rag_error = None
    yield


app = FastAPI(
    title="Mercedes-Benz Tunisia RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    # Frontend dev servers commonly choose a different localhost port
    # (for example VS Code Live Server uses 5500). Keep this limited to loopback.
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    model_name: str | None = None
    version_name: str | None = None
    fiche_url: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/api/health")
def health() -> dict[str, Any]:
    rag = getattr(app.state, "rag", None)
    if not DATA_PATH.exists():
        return {
            "status": "not_ready",
            "data_file_exists": False,
            "error": "Vehicle JSON was not found.",
        }
    if rag is None:
        return {"status": "ready", "rag_loaded": False, "message": "API and catalogue are ready; RAG loads on first chat."}
    return {"status": "ready", "rag_loaded": True, "versions_loaded": len(rag.records)}


@app.get("/api/models")
def models_catalogue() -> dict[str, Any]:
    """Return curated model cards with their version names and listed prices."""
    def normalize_name(value: str) -> str:
        value = unicodedata.normalize("NFKD", value).casefold()
        return "".join(char for char in value if not unicodedata.combining(char))

    versions_by_model: dict[str, list[dict[str, Any]]] = {}
    if DATA_PATH.exists():
        with DATA_PATH.open("r", encoding="utf-8") as data_file:
            records = json.load(data_file)
        for record in records:
            model_key = normalize_name(str(record.get("model_name", "")).strip())
            version = {
                "version_name": record.get("version_name") or "Version",
                "price_dt": record.get("price_dt"),
                "fiche_url": record.get("fiche_url"),
            }
            versions_by_model.setdefault(model_key, []).append(version)

    models = [
        {"model_name": "cla", "price_dt": 186900, "image_url": "https://catalogue.automobile.tn/big/2023/11/47037.png?t=1791985866"},
        {"model_name": "classe a", "price_dt": 154000, "image_url": "https://catalogue.automobile.tn/big/2023/09/46995.png?t=1791985866"},
        {"model_name": "classe a berline", "price_dt": 180000, "image_url": "https://catalogue.automobile.tn/big/2023/09/46994.png?t=1791985866"},
        {"model_name": "classe c", "price_dt": 209900, "image_url": "https://catalogue.automobile.tn/big/2021/11/46671.png?t=1791985866"},
        {"model_name": "classe c plug-in hybride", "price_dt": 239900, "image_url": "https://catalogue.automobile.tn/big/2025/01/47283.png?t=1791985866"},
        {"model_name": "classe e", "price_dt": 279900, "image_url": "https://catalogue.automobile.tn/big/2023/11/47034.png?t=1791985866"},
        {"model_name": "classe e plug-in hybride", "price_dt": 274900, "image_url": "https://catalogue.automobile.tn/big/2025/01/47284.png?t=1790845449"},
        {"model_name": "classe g electrique", "price_dt": 599000, "image_url": "https://catalogue.automobile.tn/big/2025/09/47460.png?t=1795595479"},
        {"model_name": "classe s plug-in hybride", "price_dt": 574000, "image_url": "https://catalogue.automobile.tn/big/2026/11/47747.png?t=1795622990"},
        {"model_name": "classe", "data_model_name": "classe v", "price_dt": 468000, "image_url": "https://catalogue.automobile.tn/big/2024/05/47140.png?t=1715188513"},
        {"model_name": "cle coupé", "price_dt": 315000, "image_url": "https://catalogue.automobile.tn/big/2024/02/47106.png?t=1791985866"},
        {"model_name": "eqe berline", "price_dt": 309000, "image_url": "https://catalogue.automobile.tn/big/2026/01/47576.png?t=1795595502"},
        {"model_name": "eqe suv", "price_dt": 399900, "image_url": "https://catalogue.automobile.tn/big/2025/02/47312.png?t=1795595506"},
        {"model_name": "gla", "price_dt": 189900, "image_url": "https://catalogue.automobile.tn/big/2023/09/46998.png?t=1791985866"},
        {"model_name": "glb", "price_dt": 224900, "image_url": "https://catalogue.automobile.tn/big/2024/09/47212.png?t=1791985866"},
        {"model_name": "glc", "price_dt": 304900, "image_url": "https://catalogue.automobile.tn/big/2023/03/46895.png?t=1791985866"},
        {"model_name": "glc coupé", "price_dt": 314900, "image_url": "https://catalogue.automobile.tn/big/2023/11/47032.png?t=1791985866"},
        {"model_name": "glc coupé plug-in hybride", "price_dt": 304900, "image_url": "https://catalogue.automobile.tn/big/2025/01/47287.png?t=1793799571"},
    ]
    for model in models:
        data_name = model.get("data_model_name", model["model_name"])
        model["versions"] = versions_by_model.get(normalize_name(data_name), [])
    return {"models": models, "model_count": len(models)}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    rag: MercedesRAG | None = getattr(app.state, "rag", None)
    if rag is None:
        try:
            rag = MercedesRAG(json_path=DATA_PATH)
            app.state.rag = rag
            app.state.rag_error = None
        except Exception as error:
            app.state.rag_error = str(error)
            raise HTTPException(
                status_code=503,
                detail="Could not initialize RAG. Check the data file and embedding model availability.",
            ) from error
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="The server is missing its GEMINI_API_KEY environment variable.",
        )

    try:
        matches = rag.search(request.message, top_k=request.top_k)
        answer = rag.answer(request.message, top_k=request.top_k, matches=matches)
    except Exception as error:
        # Return a concise server error; never include environment values/secrets.
        raise HTTPException(status_code=502, detail=f"RAG request failed: {error}") from error

    # Preserve retrieved source references for the UI, de-duplicated by URL.
    sources = []
    seen_urls = set()
    for match in matches:
        record = match.get("record", {})
        url = record.get("fiche_url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(
                Source(
                    model_name=record.get("model_name"),
                    version_name=record.get("version_name"),
                    fiche_url=url,
                )
            )

    return ChatResponse(answer=answer, sources=sources)
