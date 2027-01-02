"""
Unified Pipeline Orchestrator for RAG Question-Answering System.
Đồ án CO3101: Triển khai ánh xạ toán học cốt lõi F : (D, q) ↦ (a, E).
Kết nối 5 bước: Ingestion -> BGE-M3 Embedding -> HNSW Indexing -> Noise Filtering & Positioning -> Generation & Fact-Checking.
"""

import time
from pathlib import Path
from typing import List, Optional, Union, Dict, Any

import numpy as np

# Base imports
from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    SIMILARITY_THRESHOLD,
    RAW_DATA_DIR,
    VECTOR_SEARCH_TOP_K,
    BM25_TOP_K,
    RRF_TOP_N,
    RRF_K,
)
from src.schemas import Chunk, Evidence, RagResponse
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import SlidingWindowChunker
from src.retrieval import (
    EmbeddingEngine,
    QdrantVectorStore,
    BM25Retriever,
    RerankerEngine,
    filter_and_reorder_contexts,
    reciprocal_rank_fusion,
)
from src.retrieval.post_processing import clean_and_normalize_query, reorder_for_prompt
from src.retrieval.qdrant_store import document_key, file_digest
from src.generation.llm_client import LLMClient, build_rag_prompt, SYSTEM_PROMPT_ANTI_HALLUCINATION


class RagPipeline:
    """
    End-to-end RAG QA System Pipeline.
    Implements mathematical mapping: F: (D, q) -> (a, E)
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        top_k: int = TOP_K,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        embedding_engine: Optional[EmbeddingEngine] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.vector_top_k = VECTOR_SEARCH_TOP_K
        self.bm25_top_k = BM25_TOP_K
        self.rrf_top_n = RRF_TOP_N

        self.loader = DocumentLoader()
        self.chunker = SlidingWindowChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

        # Core engines: BGE-M3 Dense + Qdrant HNSW + BM25 Sparse + Cross-Encoder Reranker
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.vector_store = QdrantVectorStore(dim=self.embedding_engine.dimension)
        self.bm25_retriever = BM25Retriever()
        self.reranker = RerankerEngine()
        self.llm_client = llm_client or LLMClient()

        # Load existing index on disk and sync BM25
        self.vector_store.load()
        if self.vector_store.count > 0:
            self.bm25_retriever.fit(self.vector_store.chunks)

    def ingest_file(self, file_path: Union[str, Path]) -> int:
        """Index one file, preserving unrelated documents."""
        return self.ingest_files([file_path], append=True)

    def rebuild_index(self, dir_path: Union[str, Path] = RAW_DATA_DIR) -> Dict[str, Any]:
        """Replace the index with the contents of the full data root."""
        return self.ingest_directory(dir_path, incremental=False)

    def ingest_files(self, file_paths: List[Union[str, Path]], append: bool = False) -> int:
        """Append replaces only the supplied documents. Preserve the integer return type."""
        return self._index_files([Path(fp) for fp in file_paths], append=append)["new_chunks"]

    def _index_files(
        self, paths: List[Path], *, append: bool, root: Optional[Path] = None,
        skip_unchanged: bool = False,
    ) -> Dict[str, Any]:
        versions = self.vector_store.indexed_versions() if append else {}
        replacements, names, pages = {}, [], []
        for f in paths:
            if root is not None:
                part = "default" if f.parent == root else f.parent.name
            else:
                part = f.parent.name
                if not part or part.lower() in ("data", "raw"):
                    part = "default"
            key = document_key(part, f.name)
            digest = file_digest(f)
            if key in replacements:
                raise ValueError(f"Duplicate document in one partition: {part}/{f.name}")
            if skip_unchanged and versions.get(key) == digest:
                continue
            loaded = self.loader.load_file(f, partition=part)
            # Empty replacements must invalidate old hits, but a new empty file has no points.
            if not loaded and key not in versions:
                continue
            pages.extend(loaded)
            replacements[key] = digest
            names.append(f.name)

        chunks = self.chunker.chunk_documents(pages)
        # A/B_C.txt and A_B/C.txt must never share a point or RRF ID.
        for c in chunks:
            part, name = document_key(c.partition, c.source)
            c.id = f"{part}/{name}/{c.page}/{c.char_start}"

        if replacements or (root is not None and not append):
            # Parse and embed before mutating the previous index.
            dim = self.embedding_engine.dimension
            if chunks:
                vectors = self.embedding_engine.embed_texts([c.content for c in chunks])
            else:
                vectors = np.empty((0, dim), dtype=np.float32)
            try:
                if not append or self.vector_store.index is None:
                    self.vector_store.initialize_new(dim=dim)
                self.vector_store.add_chunks(chunks, vectors, replacements=replacements)
                self.vector_store.save()
            finally:
                self.bm25_retriever.fit(self.vector_store.chunks)
        return {
            "new_files": names, "new_chunks": len(chunks),
            "total_chunks": self.vector_store.count,
        }

    def ingest_directory(
        self, dir_path: Union[str, Path] = RAW_DATA_DIR, incremental: bool = False
    ) -> Dict[str, Any]:
        """Scan the default partition and its subdirectories, including changed files."""
        root = Path(dir_path)
        if not root.is_dir():
            raise NotADirectoryError(root)
        paths = sorted(
            f for f in root.rglob("*")
            if f.is_file() and f.suffix.lower() in self.loader.SUPPORTED_EXTENSIONS
            and not any(p.startswith(".") for p in f.relative_to(root).parts)
        )
        return self._index_files(
            paths, root=root, append=incremental, skip_unchanged=incremental
        )

    def remove_document(self, filename: str, partition: Optional[str] = None) -> int:
        """
        Removes a document and its chunks from the RAG pipeline:
        1. Removes vectors from HNSW Vector Store instantaneously.
        2. Re-synchronizes the BM25 lexical retriever with remaining chunks.
        Returns the number of removed chunks.
        """
        removed_count = self.vector_store.remove_by_source(filename, partition=partition)
        self.bm25_retriever.fit(self.vector_store.chunks)
        print(f"[Pipeline] Đã xóa '{filename}' ({removed_count} chunks).")
        return removed_count

    def remove_partition(self, partition: str) -> int:
        """Removes all documents and chunks associated with an entire partition."""
        removed_count = self.vector_store.remove_by_partition(partition)
        self.bm25_retriever.fit(self.vector_store.chunks)
        print(f"[Pipeline] Đã xóa phân vùng '{partition}' ({removed_count} chunks).")
        return removed_count

    def query(
        self,
        question: str,
        top_k: Optional[Union[int, str]] = None,
        similarity_threshold: Optional[float] = None,
        model_name: Optional[str] = None,
        gemini_key: Optional[str] = None,
        partition: Optional[str] = None,
    ) -> RagResponse:
        """
        Executes the 5-step RAG pipeline for a given user query:
        F: (D, q) -> (a, E)
        Thread-safe: allows per-query parameter overrides without mutating global instance state.
        Supports targeted partition/collection retrieval filtering.
        """
        start_time = time.perf_counter()
        # Support query(question, partition) and legacy query(question, top_k).
        # The HTTP request schema still validates top_k as an integer.
        if isinstance(top_k, str):
            if partition is not None:
                raise TypeError("partition supplied twice")
            partition, top_k = top_k, None

        # Step 0: Chuẩn hóa câu hỏi
        normalized_q = clean_and_normalize_query(question)

        # Active LLM Client (cho phép ghi đè API key / model theo từng truy vấn)
        active_llm = self.llm_client
        if (gemini_key is not None) or (model_name and model_name.strip()):
            active_llm = LLMClient(
                gemini_api_key=gemini_key if gemini_key is not None else self.llm_client.gemini_key,
                model_name=model_name or self.llm_client.model_name,
            )

        search_query = normalized_q

        raw_k = top_k if (top_k is not None and top_k > 0) else self.top_k
        # Giới hạn ba bằng chứng cuối cùng, kể cả khi API yêu cầu nhiều hơn.
        k = min(3, max(1, raw_k))
        threshold = similarity_threshold if similarity_threshold is not None else self.similarity_threshold

        if not normalized_q:
            return RagResponse(
                question=question,
                answer="Vui lòng nhập câu hỏi hợp lệ.",
                evidences=[],
                latency_seconds=0.0,
                model_used="none",
                dense_count=0,
                sparse_count=0,
                fused_count=0,
                filtered_count=0,
                partition_used=partition or "all",
            )

        # Step 1: BGE-M3 Dense Search qua Qdrant HNSW + lọc ngưỡng Cosine Similarity
        query_embedding = self.embedding_engine.embed_query(search_query)
        raw_dense_chunks = self.vector_store.search(query_embedding, top_k=self.vector_top_k, partition=partition)
        dense_chunks = filter_and_reorder_contexts(raw_dense_chunks, threshold=threshold)
        dense_count = len(dense_chunks)

        # Step 2: BM25 Sparse Lexical Search (Mỗi bên lấy 15 chunks)
        sparse_pairs = self.bm25_retriever.search(search_query, top_k=self.bm25_top_k, partition=partition)
        sparse_chunks = [c for c, _ in sparse_pairs]
        sparse_count = len(sparse_chunks)

        # Step 3: RRF (Reciprocal Rank Fusion) dung hợp cả hai lấy tổng 10 chunks
        fused_candidates = reciprocal_rank_fusion(
            dense_results=dense_chunks,
            sparse_results=sparse_chunks,
            k_rrf=RRF_K,
            top_n=self.rrf_top_n,  # Tổng lấy 10 chunks
        )
        fused_count = len(fused_candidates)

        # Step 4: Rerank với Cross-Encoder BAAI/bge-reranker-v2-m3 và lấy Top-k (như File 3)
        if fused_candidates:
            reranked_pairs = self.reranker.rerank(
                query=search_query,
                candidates=fused_candidates,
                top_k=k,
            )
            # Giữ điểm riêng cho từng truy vấn, tránh sửa các chunk dùng chung của BM25.
            ranked_chunks = [
                chunk.model_copy(update={"score": score})
                for chunk, score in reranked_pairs
            ]
            # Sắp trước khi đánh số để prompt và evidences dùng cùng một thứ tự.
            valid_chunks = reorder_for_prompt(ranked_chunks)
            filtered_count = len(valid_chunks)

            # Tập bằng chứng minh bạch E
            evidences = [
                Evidence(
                    citation_id=idx,
                    chunk=chunk.content,
                    source=chunk.source,
                    partition=getattr(chunk, "partition", "default"),
                    page=chunk.page,
                    score=round(chunk.score, 4),
                )
                for idx, chunk in enumerate(valid_chunks, start=1)
            ]
        else:
            valid_chunks = []
            evidences = []
            filtered_count = 0

        # Step 5: Gọi mô hình sinh phản hồi (LLM Generation)
        if not valid_chunks:
            final_answer = (
                f"Dựa trên tài liệu được cung cấp, không tìm thấy thông tin nào phù hợp hoặc "
                f"các đoạn trích không đạt ngưỡng tương quan (τ ≥ {threshold:.2f}) để trả lời câu hỏi."
            )
            model_used = "Relevance-Threshold-Filter"
        else:
            user_prompt = build_rag_prompt(
                question=search_query,
                context_chunks=valid_chunks,
            )

            raw_answer, model_used = active_llm.generate_response(
                prompt=user_prompt,
                system_instruction=SYSTEM_PROMPT_ANTI_HALLUCINATION,
                context_chunks_for_fallback=valid_chunks,
            )
            final_answer = raw_answer

        latency = time.perf_counter() - start_time

        return RagResponse(
            question=question,
            answer=final_answer,
            contexts=valid_chunks,
            evidences=evidences,
            latency_seconds=round(latency, 3),
            model_used=model_used,
            dense_count=dense_count,
            sparse_count=sparse_count,
            fused_count=fused_count,
            filtered_count=filtered_count,
            partition_used=partition or "all",
        )
