"""
FastAPI dependency providers reading initialized services from app.state.
"""

from fastapi import Request

from src.pipeline import RagPipeline
from src.ui.exceptions import PipelineNotReadyError


def get_pipeline(request: Request) -> RagPipeline:
    """Return the shared RagPipeline instance stored on app.state during lifespan."""
    pipeline = getattr(request.app.state, "rag_pipeline", None)
    if pipeline is None:
        raise PipelineNotReadyError("Pipeline chưa sẵn sàng")
    return pipeline
