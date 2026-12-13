"""
Qdrant Vector Store module using local embedded Qdrant (qdrant-client).
Configures HNSW index (m=16, ef_construct=200, hnsw_ef=50) with Distance.COSINE
and native metadata Payload Filtering for partitions and document deletion.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import uuid
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HnswConfigDiff,
    MatchValue,
    PointStruct,
    SearchParams,
    VectorParams,
)

from src.schemas import Chunk
from src.config import (
    HNSW_M,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    QDRANT_STORAGE_DIR,
    QDRANT_COLLECTION_NAME,
)


class QdrantVectorStore:
    """
    Manages building, persisting, filtering, deleting, and querying chunks in local Qdrant.
    """

    def __init__(
        self,
        dim: int = 1024,
        M: int = HNSW_M,
        ef_c: int = HNSW_EF_CONSTRUCTION,
        ef_s: int = HNSW_EF_SEARCH,
        storage_path: Path = QDRANT_STORAGE_DIR,
        collection_name: str = QDRANT_COLLECTION_NAME,
    ):
        self.dim = dim
        self.M = M
        self.ef_c = ef_c
        self.ef_s = ef_s
        self.storage_path = Path(storage_path)
        self.collection_name = collection_name

        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.client: QdrantClient = QdrantClient(path=str(self.storage_path))
        self.chunks_metadata: List[Dict[str, Any]] = []

    @property
    def index(self) -> Optional[QdrantClient]:
        """Compatibility property indicating whether the Qdrant collection exists."""
        if self.client.collection_exists(self.collection_name):
            return self.client
        return None

    def initialize_new(self, dim: Optional[int] = None):
        """Re-creates an empty Qdrant collection with configured HNSW parameters."""
        if dim:
            self.dim = dim
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=self.M, ef_construct=self.ef_c),
        )
        self.chunks_metadata = []

    @property
    def count(self) -> int:
        """Returns the number of indexed vectors in Qdrant."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return self.client.count(collection_name=self.collection_name, exact=True).count

    @property
    def chunks(self) -> List[Chunk]:
        """Returns all indexed chunks as Chunk objects."""
        return [Chunk(**self._clean_payload(m)) for m in self.chunks_metadata]

    @staticmethod
    def _clean_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": payload["id"],
            "content": payload["content"],
            "source": payload["source"],
            "partition": payload.get("partition", "default"),
            "page": payload.get("page"),
            "char_start": payload.get("char_start"),
            "char_end": payload.get("char_end"),
            "score": payload.get("score"),
        }

    def _sync_metadata_from_qdrant(self):
        """Loads all payloads from Qdrant into chunks_metadata for BM25 & stats sync."""
        self.chunks_metadata = []
        if not self.client.collection_exists(self.collection_name):
            return
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                if p.payload:
                    self.chunks_metadata.append(self._clean_payload(p.payload))
            if next_offset is None:
                break
            offset = next_offset

    def get_indexed_sources(self, partition: Optional[str] = None) -> set:
        """Returns the set of unique document filenames currently stored in the index."""
        sources = set()
        target_part = (
            partition.lower()
            if partition and partition.lower() not in ("all", "*", "tất cả")
            else None
        )
        for meta in self.chunks_metadata:
            part = str(meta.get("partition", "default")).lower()
            if target_part and part != target_part:
                continue
            src = meta.get("source")
            if src:
                sources.add(Path(src).name)
                sources.add(str(src))
                sources.add(f"{part}/{Path(src).name}")
        return sources

    def remove_by_source(self, filename: str, partition: Optional[str] = None) -> int:
        """
        Removes all points belonging to the specified file name/source using Qdrant Payload Filter.
        Returns the number of removed chunks.
        """
        if not self.client.collection_exists(self.collection_name) or not self.chunks_metadata:
            return 0

        target_name = Path(filename).name.lower()
        target_part = (
            partition.lower()
            if partition and partition.lower() not in ("all", "*", "tất cả")
            else None
        )

        before_count = len(self.chunks_metadata)
        conditions = [FieldCondition(key="source_name_lower", match=MatchValue(value=target_name))]
        if target_part:
            conditions.append(FieldCondition(key="partition_lower", match=MatchValue(value=target_part)))

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=Filter(must=conditions)),
        )
        self._sync_metadata_from_qdrant()
        return max(0, before_count - len(self.chunks_metadata))

    def remove_by_partition(self, partition: str) -> int:
        """
        Removes all points belonging to a partition using Qdrant Payload Filter.
        Returns the number of removed chunks.
        """
        if not self.client.collection_exists(self.collection_name) or not self.chunks_metadata:
            return 0

        target_part = partition.lower()
        before_count = len(self.chunks_metadata)
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="partition_lower", match=MatchValue(value=target_part))]
                )
            ),
        )
        self._sync_metadata_from_qdrant()
        return max(0, before_count - len(self.chunks_metadata))

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Upserts vectors and chunk payloads into the Qdrant collection.
        """
        if len(chunks) == 0:
            return

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Embedding count ({embeddings.shape[0]}) does not match chunks count ({len(chunks)})"
            )

        actual_dim = int(embeddings.shape[1])
        if not self.client.collection_exists(self.collection_name):
            self.initialize_new(dim=actual_dim)

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        points: List[PointStruct] = []
        for idx, chunk in enumerate(chunks):
            payload = chunk.model_dump()
            payload["source_name_lower"] = Path(chunk.source).name.lower() if chunk.source else ""
            payload["partition_lower"] = str(chunk.partition or "default").lower()
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id))
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector=embeddings[idx].tolist(),
                    payload=payload,
                )
            )
            self.chunks_metadata.append(self._clean_payload(payload))

        # Upsert in batches of 128
        batch_size = 128
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )

    @staticmethod
    def _make_chunk_from_meta(meta: Dict[str, Any], score: float) -> Chunk:
        return Chunk(
            id=meta["id"],
            content=meta["content"],
            source=meta["source"],
            partition=meta.get("partition", "default"),
            page=meta.get("page"),
            char_start=meta.get("char_start"),
            char_end=meta.get("char_end"),
            score=score,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        partition: Optional[str] = None,
    ) -> List[Chunk]:
        """
        Searches the Qdrant collection for the top-k most similar chunks.
        Uses native Qdrant Payload Filter when partition is specified.
        """
        if not self.client.collection_exists(self.collection_name) or self.count == 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 2:
            query_vec = query_vec[0]

        is_filtered = bool(partition and partition.lower() not in ("all", "*", "tất cả"))
        q_filter = None
        if is_filtered:
            q_filter = Filter(
                must=[
                    FieldCondition(
                        key="partition_lower",
                        match=MatchValue(value=partition.lower()),
                    )
                ]
            )

        res = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec.tolist(),
            query_filter=q_filter,
            limit=top_k,
            search_params=SearchParams(hnsw_ef=self.ef_s),
            with_payload=True,
        )

        return [
            self._make_chunk_from_meta(p.payload, float(p.score))
            for p in res.points
            if p.payload
        ]

    def save(self):
        """Qdrant local storage persists automatically on upsert/delete."""
        return

    def load(self) -> bool:
        """
        Loads metadata from existing local Qdrant collection if present.
        """
        if not self.client.collection_exists(self.collection_name):
            return False
        self._sync_metadata_from_qdrant()
        return len(self.chunks_metadata) > 0
