"""
FastAPI High-Performance Web Server for RAG Question-Answering System.
Đồ án tổng hợp CO3101 - Hướng Trí tuệ Nhân tạo - ĐH Bách Khoa ĐHQG-HCM.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(BASE_DIR / ".env")

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GEMINI_API_KEY,
    LLM_MODEL_NAME,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from src.generation.llm_client import LLMClient
from src.pipeline import RagPipeline
from src.retrieval.embedding import EmbeddingEngine
from src.ui.exceptions import ServiceError
from src.ui.routers import documents, partitions, query, system


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding_engine = EmbeddingEngine()
    llm_client = LLMClient(
        gemini_api_key=GEMINI_API_KEY,
        model_name=LLM_MODEL_NAME,
    )
    rag_pipeline = RagPipeline(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        top_k=TOP_K,
        similarity_threshold=SIMILARITY_THRESHOLD,
        embedding_engine=embedding_engine,
        llm_client=llm_client,
    )
    app.state.rag_pipeline = rag_pipeline
    print(
        f"[Server] Sẵn sàng tại http://127.0.0.1:8000 | "
        f"Kho vector Qdrant: {rag_pipeline.vector_store.count} chunks"
    )
    yield
    app.state.rag_pipeline = None


app = FastAPI(
    title="CO3101 RAG QA Studio",
    description="Hệ thống Hỏi - Đáp Tài liệu RAG tốc độ cao - ĐH Bách Khoa ĐHQG-HCM",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": str(exc),
            "error": {"code": exc.code, "message": str(exc)},
        },
    )


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


app.include_router(query.router)
app.include_router(partitions.router)
app.include_router(documents.router)
app.include_router(system.router)
