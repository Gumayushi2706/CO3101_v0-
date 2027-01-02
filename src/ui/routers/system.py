"""
System statistics, indexing, and runtime configuration endpoints.
"""

import time

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from src.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_M,
)
from src.pipeline import RagPipeline
from src.schemas import (
    ConfigUpdateRequest,
    IncrementalIndexResponse,
    RebuildIndexResponse,
    StatsResponse,
    StatusMessageResponse,
)
from src.ui import storage
from src.ui.dependencies import get_pipeline
from src.ui.exceptions import InvalidInputError

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/stats", response_model=StatsResponse)
async def get_stats(rag_pipeline: RagPipeline = Depends(get_pipeline)):
    return {
        "raw_files_count": sum(1 for _ in storage.iter_documents()),
        "vector_count": rag_pipeline.vector_store.count,
        "bm25_count": rag_pipeline.bm25_retriever.count,
        "chunk_size": rag_pipeline.chunk_size,
        "chunk_overlap": rag_pipeline.chunk_overlap,
        "top_k": rag_pipeline.top_k,
        "similarity_threshold": rag_pipeline.similarity_threshold,
        "vector_top_k": rag_pipeline.vector_top_k,
        "bm25_top_k": rag_pipeline.bm25_top_k,
        "rrf_top_n": rag_pipeline.rrf_top_n,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "hnsw_m": HNSW_M,
        "hnsw_ef_construction": HNSW_EF_CONSTRUCTION,
        "hnsw_ef_search": HNSW_EF_SEARCH,
        "current_model": rag_pipeline.llm_client.model_name,
    }


@router.post("/index/incremental", response_model=IncrementalIndexResponse)
async def incremental_index(rag_pipeline: RagPipeline = Depends(get_pipeline)):
    t0 = time.time()
    async with storage.index_lock:
        res = await run_in_threadpool(
            rag_pipeline.ingest_directory, storage.RAW_DATA_DIR, incremental=True
        )
    duration = time.time() - t0

    return {
        "status": "success",
        "new_files": len(res["new_files"]),
        "new_chunks": res["new_chunks"],
        "duration_seconds": round(duration, 2),
        "total_vectors": res["total_chunks"],
    }


@router.post("/index/rebuild", response_model=RebuildIndexResponse)
async def rebuild_index(rag_pipeline: RagPipeline = Depends(get_pipeline)):
    t0 = time.time()
    async with storage.index_lock:
        res = await run_in_threadpool(
            rag_pipeline.ingest_directory, storage.RAW_DATA_DIR, incremental=False
        )
    duration = time.time() - t0

    return {
        "status": "success",
        "chunks_indexed": res["new_chunks"],
        "duration_seconds": round(duration, 2),
        "total_vectors": res["total_chunks"],
    }


@router.post("/config", response_model=StatusMessageResponse)
async def update_config(
    config: ConfigUpdateRequest,
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    chunk_size = config.chunk_size if config.chunk_size is not None else rag_pipeline.chunk_size
    chunk_overlap = (
        config.chunk_overlap if config.chunk_overlap is not None else rag_pipeline.chunk_overlap
    )
    if chunk_overlap >= chunk_size:
        raise InvalidInputError("Độ chồng lấp phải nhỏ hơn kích thước đoạn")

    if config.chunk_size is not None:
        rag_pipeline.chunk_size = config.chunk_size
        rag_pipeline.chunker.chunk_size = config.chunk_size
    if config.chunk_overlap is not None:
        rag_pipeline.chunk_overlap = config.chunk_overlap
        rag_pipeline.chunker.chunk_overlap = config.chunk_overlap
    if config.top_k is not None:
        rag_pipeline.top_k = config.top_k
    if config.similarity_threshold is not None:
        rag_pipeline.similarity_threshold = config.similarity_threshold
    if config.vector_top_k is not None:
        rag_pipeline.vector_top_k = config.vector_top_k
    if config.bm25_top_k is not None:
        rag_pipeline.bm25_top_k = config.bm25_top_k
    if config.rrf_top_n is not None:
        rag_pipeline.rrf_top_n = config.rrf_top_n
    if config.model_name is not None and config.model_name.strip():
        rag_pipeline.llm_client.model_name = config.model_name.strip()
    if config.gemini_key is not None and config.gemini_key.strip():
        rag_pipeline.llm_client.gemini_key = config.gemini_key.strip()

    return {"status": "success", "message": "Đã cập nhật cấu hình pipeline thành công"}
