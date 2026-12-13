"""
Query endpoint for single-turn RAG question answering.
"""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from src.pipeline import RagPipeline
from src.schemas import QueryRequest, RagResponse
from src.ui.dependencies import get_pipeline
from src.ui.exceptions import InvalidInputError

router = APIRouter(prefix="/api", tags=["Query"])


@router.post("/query", response_model=RagResponse)
async def query_endpoint(
    req: QueryRequest,
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    if not req.question or not req.question.strip():
        raise InvalidInputError("Câu hỏi không được để trống")

    res = await run_in_threadpool(
        rag_pipeline.query,
        question=req.question,
        top_k=req.top_k if req.top_k is not None else rag_pipeline.top_k,
        similarity_threshold=(
            req.similarity_threshold
            if req.similarity_threshold is not None
            else rag_pipeline.similarity_threshold
        ),
        model_name=req.model_name,
        gemini_key=req.gemini_key,
        partition=req.partition,
    )

    return {
        "question": res.question,
        "answer": res.answer,
        "latency_seconds": res.latency_seconds,
        "model_used": res.model_used,
        "dense_count": res.dense_count,
        "sparse_count": res.sparse_count,
        "fused_count": res.fused_count,
        "filtered_count": res.filtered_count,
        "partition_used": res.partition_used,
        "evidences": [e.to_dict() for e in res.evidences],
    }
