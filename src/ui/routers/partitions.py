"""
Document partition management endpoints.
"""

import shutil
from collections import Counter

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from src.pipeline import RagPipeline
from src.schemas import (
    CreatePartitionRequest,
    DeletePartitionResponse,
    PartitionsResponse,
    StatusMessageResponse,
)
from src.ui import storage
from src.ui.dependencies import get_pipeline
from src.ui.exceptions import (
    InvalidInputError,
    ResourceConflictError,
    ResourceNotFoundError,
    StorageOperationError,
)

router = APIRouter(prefix="/api/partitions", tags=["Partitions"])


@router.get("", response_model=PartitionsResponse)
async def list_partitions(rag_pipeline: RagPipeline = Depends(get_pipeline)):
    file_counts = Counter(part.lower() for part, _ in storage.iter_documents())
    chunk_counts = Counter(
        str(m.get("partition") or "default").lower()
        for m in rag_pipeline.vector_store.chunks_metadata
    )

    partitions = [
        {
            "id": "all",
            "name": "Tất cả tài liệu",
            "is_default": False,
            "is_all": True,
            "file_count": sum(file_counts.values()),
            "vector_count": rag_pipeline.vector_store.count,
        }
    ]
    for name in ["default", *(d.name for d in storage.list_partition_dirs())]:
        is_default = name == storage.DEFAULT_PARTITION
        partitions.append({
            "id": name,
            "name": "Default" if is_default else name,
            "is_default": is_default,
            "is_all": False,
            "file_count": file_counts[name.lower()],
            "vector_count": chunk_counts[name.lower()],
        })
    return {"partitions": partitions}


@router.post("", response_model=StatusMessageResponse)
async def create_partition(req: CreatePartitionRequest):
    name = storage.validate_partition_name(req.name)
    if name.lower() in storage.DEFAULT_ALIASES:
        raise ResourceConflictError("Tên phân vùng trùng với phân vùng hệ thống")

    part_dir, _ = storage.resolve_partition(name)
    if part_dir.exists():
        raise ResourceConflictError("Phân vùng này đã tồn tại")

    try:
        part_dir.mkdir(parents=True)
    except OSError as exc:
        raise StorageOperationError(f"Không thể tạo thư mục phân vùng: {exc}") from exc
    return {"status": "success", "message": f"Đã tạo phân vùng '{name}' thành công"}


@router.delete("/{partition_name}", response_model=DeletePartitionResponse)
async def delete_partition(
    partition_name: str,
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    part_dir, name = storage.resolve_partition(partition_name)
    if name == storage.DEFAULT_PARTITION:
        raise InvalidInputError("Không thể xóa phân vùng mặc định")
    if not part_dir.is_dir():
        raise ResourceNotFoundError(f"Không tìm thấy phân vùng '{name}'")

    async with storage.index_lock:
        try:
            await run_in_threadpool(shutil.rmtree, part_dir)
        except OSError as exc:
            raise StorageOperationError(f"Lỗi khi xóa thư mục phân vùng: {exc}") from exc
        removed_chunks = await run_in_threadpool(rag_pipeline.remove_partition, name)

    return {
        "status": "success",
        "message": f"Đã xóa thành công phân vùng '{name}'",
        "removed_chunks": removed_chunks,
        "total_vectors": rag_pipeline.vector_store.count,
    }
