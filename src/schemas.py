"""
Pydantic Schemas for RAG Question-Answering System.
Defines data structures for Chunks, Evidence, and System Responses.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A text chunk extracted from a document with full metadata traceability."""
    id: str = Field(..., description="Unique identifier of the chunk (e.g., doc_0_chunk_1)")
    content: str = Field(..., description="Raw text content of the chunk")
    source: str = Field(..., description="Origin source document file name")
    partition: Optional[str] = Field("default", description="Partition/Folder name to which the chunk belongs")
    page: Optional[int] = Field(None, description="Page number where the chunk originates (1-indexed)")
    char_start: Optional[int] = Field(None, description="Start character offset in page/document")
    char_end: Optional[int] = Field(None, description="End character offset in page/document")
    score: Optional[float] = Field(None, description="Cosine on dense retrieval, reranker score in final contexts")


class Evidence(BaseModel):
    """
    Transparent citation evidence item:
    e_i = (citation_id, chunk_i, source_i, page_i, score_i, partition_i)
    """
    citation_id: int = Field(1, description="Sequential citation index [1], [2], ...")
    chunk: str = Field(..., description="Text content of the cited evidence")
    source: str = Field(..., description="Origin file name")
    partition: Optional[str] = Field("default", description="Partition name")
    page: Optional[int] = Field(None, description="Page number (1-indexed)")
    score: float = Field(..., description="Cross-encoder reranker score")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "chunk": self.chunk,
            "source": self.source,
            "partition": self.partition,
            "page": self.page,
            "score": round(self.score, 4),
        }


class RagResponse(BaseModel):
    """
    Mathematical mapping output: F: (D, q) -> (a, E)
    Contains the answer, transparent evidence set, and operational telemetry.
    """
    question: str = Field(..., description="Original user query q")
    answer: str = Field(..., description="Generated natural language answer a")
    # Module interface only. The HTTP endpoint already sends the text via evidences.
    contexts: List[Chunk] = Field(default_factory=list, max_length=3, exclude=True)
    evidences: List[Evidence] = Field(default_factory=list, description="Transparent citation evidence set E")
    latency_seconds: float = Field(0.0, description="End-to-end execution latency in seconds")
    model_used: str = Field("unknown", description="LLM provider and model used to generate answer")
    dense_count: int = Field(15, description="Dense candidates after cosine filtering")
    sparse_count: int = Field(15, description="Number of candidate chunks from sparse BM25 search (top 15)")
    fused_count: int = Field(10, description="Total chunks selected after fusion (top 10)")
    filtered_count: int = Field(0, description="Final evidence count after reranking")
    partition_used: Optional[str] = Field("all", description="Target partition used for search filtering")

    @property
    def latency_ms(self) -> int:
        """Elapsed milliseconds for Python callers of RagPipeline.query."""
        return round(self.latency_seconds * 1000)


# ---------------------------------------------------------------------------
# API Request & Response Contracts
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = Field(None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    model_name: Optional[str] = None
    gemini_key: Optional[str] = None
    partition: Optional[str] = "all"


class CreatePartitionRequest(BaseModel):
    name: str


class ConfigUpdateRequest(BaseModel):
    chunk_size: Optional[int] = Field(None, ge=100, le=10000)
    chunk_overlap: Optional[int] = Field(None, ge=0, le=2000)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    vector_top_k: Optional[int] = Field(None, ge=1, le=100)
    bm25_top_k: Optional[int] = Field(None, ge=1, le=100)
    rrf_top_n: Optional[int] = Field(None, ge=1, le=100)
    model_name: Optional[str] = None
    gemini_key: Optional[str] = None


class StatusMessageResponse(BaseModel):
    status: str
    message: str


class StatsResponse(BaseModel):
    raw_files_count: int
    vector_count: int
    bm25_count: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float
    vector_top_k: int
    bm25_top_k: int
    rrf_top_n: int
    embedding_model: str
    embedding_dim: int
    hnsw_m: int
    hnsw_ef_construction: int
    hnsw_ef_search: int
    current_model: str


class PartitionInfo(BaseModel):
    id: str
    name: str
    is_default: bool
    is_all: bool
    file_count: int
    vector_count: int


class PartitionsResponse(BaseModel):
    partitions: List[PartitionInfo]


class DeletePartitionResponse(BaseModel):
    status: str
    message: str
    removed_chunks: int
    total_vectors: int


class DocumentInfo(BaseModel):
    name: str
    partition: str
    extension: str
    size_kb: float
    modified_time: str
    is_indexed: bool


class DocumentsListResponse(BaseModel):
    documents: List[DocumentInfo]


class FailedFile(BaseModel):
    name: str
    reason: str


class UploadDocumentsResponse(BaseModel):
    status: str
    partition: str
    uploaded_files: List[str]
    failed_files: List[FailedFile] = Field(default_factory=list)
    new_chunks: int
    total_vectors: int


class LocateRequest(BaseModel):
    filename: str
    partition: Optional[str] = "default"
    page: Optional[int] = None
    text: str = Field(..., min_length=1, max_length=20000)


class LocateResponse(BaseModel):
    """Where a passage sits in its document: a page image with boxes (PDF) or surrounding text."""
    kind: str
    found: bool
    page: Optional[int] = None
    page_count: Optional[int] = None
    image: Optional[str] = None
    rects: List[List[float]] = Field(default_factory=list)
    before: str = ""
    match: str = ""
    after: str = ""
    position_percent: Optional[int] = None


class DeleteDocumentResponse(BaseModel):
    status: str
    message: str
    removed_chunks: int
    total_vectors: int


class IncrementalIndexResponse(BaseModel):
    status: str
    new_files: int
    new_chunks: int
    duration_seconds: float
    total_vectors: int


class RebuildIndexResponse(BaseModel):
    status: str
    chunks_indexed: int
    duration_seconds: float
    total_vectors: int
