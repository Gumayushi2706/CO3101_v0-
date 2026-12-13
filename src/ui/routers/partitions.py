"""
Document partition management endpoints.
"""

import shutil

from fastapi import APIRouter, Depends

from src.config import RAW_DATA_DIR
from src.pipeline import RagPipeline
from src.schemas import (
    CreatePartitionRequest,
    DeletePartitionResponse,
    PartitionsResponse,
    StatusMessageResponse,
)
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
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    default_files = [
        f for f in RAW_DATA_DIR.glob("*.*") if f.is_file() and not f.name.startswith(".")
    ]
    subfolders = sorted(
        [d for d in RAW_DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")],
        key=lambda x: x.name,
    )

    part_chunk_counts: dict[str, int] = {}
    if rag_pipeline.vector_store.chunks_metadata:
        for m in rag_pipeline.vector_store.chunks_metadata:
            p = str(m.get("partition", "default"))
            part_chunk_counts[p] = part_chunk_counts.get(p, 0) + 1

    total_files = len(default_files)
    sub_parts = []
    for d in subfolders:
        sub_files = [f for f in d.glob("*.*") if f.is_file() and not f.name.startswith(".")]
        total_files += len(sub_files)
        sub_parts.append({
            "id": d.name,
            "name": d.name,
            "is_default": False,
            "is_all": False,
            "file_count": len(sub_files),
            "vector_count": part_chunk_counts.get(d.name, 0),
        })

    partitions = [
        {
            "id": "all",
            "name": "Tất cả tài liệu",
            "is_default": False,
            "is_all": True,
            "file_count": total_files,
            "vector_count": rag_pipeline.vector_store.count,
        },
        {
            "id": "default",
            "name": "Default",
            "is_default": True,
            "is_all": False,
            "file_count": len(default_files),
            "vector_count": part_chunk_counts.get("default", 0),
        },
        *sub_parts,
    ]
    return {"partitions": partitions}


@router.post("", response_model=StatusMessageResponse)
async def create_partition(req: CreatePartitionRequest):
    name = req.name.strip()
    if not name:
        raise InvalidInputError("Tên phân vùng không được để trống")

    invalid_chars = set(r'\/:*?"<>|')
    if any(ch in invalid_chars for ch in name) or name.startswith("."):
        raise InvalidInputError("Tên phân vùng chứa ký tự không hợp lệ")

    if name.lower() in ("default", "all", "chung", "tất cả"):
        raise ResourceConflictError("Tên phân vùng trùng với phân vùng hệ thống")

    part_dir = RAW_DATA_DIR / name
    if part_dir.exists():
        raise ResourceConflictError("Phân vùng này đã tồn tại")

    part_dir.mkdir(parents=True, exist_ok=True)
    return {"status": "success", "message": f"Đã tạo phân vùng '{name}' thành công"}


@router.delete("/{partition_name}", response_model=DeletePartitionResponse)
async def delete_partition(
    partition_name: str,
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    clean_name = partition_name.strip()
    if clean_name.lower() in ("default", "all", "chung", "tất cả"):
        raise InvalidInputError("Không thể xóa phân vùng mặc định")

    part_dir = RAW_DATA_DIR / clean_name
    if not part_dir.exists() or not part_dir.is_dir():
        raise ResourceNotFoundError(f"Không tìm thấy phân vùng '{clean_name}'")

    try:
        shutil.rmtree(part_dir)
    except Exception as exc:
        raise StorageOperationError(f"Lỗi khi xóa thư mục phân vùng: {exc}") from exc

    removed_chunks = rag_pipeline.remove_partition(clean_name)

    return {
        "status": "success",
        "message": f"Đã xóa thành công phân vùng '{clean_name}'",
        "removed_chunks": removed_chunks,
        "total_vectors": rag_pipeline.vector_store.count,
    }
