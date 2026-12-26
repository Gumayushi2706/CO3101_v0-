"""
Document listing, upload, and deletion endpoints.
"""

import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from src.config import RAW_DATA_DIR
from src.pipeline import RagPipeline
from src.retrieval.qdrant_store import document_key, file_digest
from src.schemas import (
    DeleteDocumentResponse,
    DocumentsListResponse,
    UploadDocumentsResponse,
)
from src.ui.dependencies import get_pipeline
from src.ui.exceptions import (
    InvalidInputError,
    ResourceNotFoundError,
    StorageOperationError,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.get("", response_model=DocumentsListResponse)
async def list_documents(
    partition: Optional[str] = Query(None),
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    return await run_in_threadpool(_list_documents, partition, rag_pipeline)


def _list_documents(partition, rag_pipeline):
    files_data = []
    versions = rag_pipeline.vector_store.indexed_versions()
    legacy = {
        document_key(m.get("partition"), m["source"])
        for m in rag_pipeline.vector_store.chunks_metadata if not m.get("source_sha256")
    }
    target_part = (
        partition.lower()
        if partition and partition.lower() not in ("all", "*", "tất cả")
        else None
    )

    def process_file(f: Path, part: str) -> None:
        if f.is_file() and not f.name.startswith("."):
            stat = f.stat()
            key = document_key(part, f.name)
            # Legacy payloads lack a digest until the first incremental refresh.
            if key in versions and versions[key] is None:
                is_indexed = key in legacy
            else:
                is_indexed = key in versions and versions[key] == file_digest(f)
            files_data.append({
                "name": f.name,
                "partition": part,
                "extension": f.suffix.lower(),
                "size_kb": round(stat.st_size / 1024, 2),
                "modified_time": time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)
                ),
                "is_indexed": is_indexed,
            })

    if RAW_DATA_DIR.exists():
        if target_part is None or target_part == "default":
            for f in RAW_DATA_DIR.glob("*.*"):
                process_file(f, "default")

        for d in RAW_DATA_DIR.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                if target_part is None or d.name.lower() == target_part:
                    for f in d.glob("*.*"):
                        process_file(f, d.name)

    return {"documents": sorted(files_data, key=lambda x: (x["partition"], x["name"]))}


def _document_folder(part: str) -> Path:
    if part == "default":
        return RAW_DATA_DIR
    if (not part or part.startswith(".") or part.lower() in ("all", "*", "tất cả")
            or any(c in part for c in '/\\:*?"<>|')):
        raise InvalidInputError("Phân vùng không hợp lệ")
    folder = RAW_DATA_DIR / part
    if folder.resolve() != RAW_DATA_DIR.resolve() / part:
        raise InvalidInputError("Phân vùng không hợp lệ")
    return folder


@router.post("/upload", response_model=UploadDocumentsResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    partition: str = Form("default"),
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    target_part = partition.strip()
    if not target_part or target_part.lower() in ("default", "all", "chung"):
        dest_dir = RAW_DATA_DIR
        actual_part = "default"
    else:
        dest_dir = _document_folder(target_part)
        actual_part = target_part

    dest_dir.mkdir(parents=True, exist_ok=True)
    uploaded = []
    for file in files:
        if not file.filename or file.filename.startswith("."):
            continue
        file_path = dest_dir / Path(file.filename).name
        if file_path.is_symlink() or file_path.name.startswith("."):
            raise InvalidInputError("Tên tệp không hợp lệ")
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        uploaded.append(file_path.name)

    new_chunks = 0
    if uploaded:
        res = await run_in_threadpool(
            rag_pipeline.ingest_directory, RAW_DATA_DIR, incremental=True
        )
        new_chunks = res.get("new_chunks", 0)

    return {
        "status": "success",
        "partition": actual_part,
        "uploaded_files": uploaded,
        "new_chunks": new_chunks,
        "total_vectors": rag_pipeline.vector_store.count,
    }


async def _do_delete_document(
    filename: str,
    rag_pipeline: RagPipeline,
    partition: Optional[str] = None,
):
    safe_name = Path(filename).name
    part = (partition or "default").strip()
    if part.lower() in ("default", "chung"):
        part = "default"
    if not part or not safe_name or safe_name.startswith(".") or safe_name != filename:
        raise InvalidInputError("Tên tệp hoặc phân vùng không hợp lệ")
    path = _document_folder(part) / safe_name
    file_deleted = False
    if path.is_file():
        try:
            path.unlink()
            file_deleted = True
        except OSError as exc:
            raise StorageOperationError(f"Không thể xóa tệp: {exc}") from exc

    removed_chunks = rag_pipeline.remove_document(safe_name, partition=part)

    if not file_deleted and removed_chunks == 0:
        raise ResourceNotFoundError(
            f"Không tìm thấy tài liệu hoặc chỉ mục của '{safe_name}'"
        )

    return {
        "status": "success",
        "message": f"Đã xóa thành công tài liệu '{safe_name}'",
        "removed_chunks": removed_chunks,
        "total_vectors": rag_pipeline.vector_store.count,
    }


@router.delete("/{filename:path}", response_model=DeleteDocumentResponse)
async def delete_document_path(
    filename: str,
    partition: Optional[str] = Query(None),
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    return await _do_delete_document(filename, rag_pipeline, partition=partition)


@router.delete("", response_model=DeleteDocumentResponse)
async def delete_document_query(
    filename: str = Query(None),
    partition: Optional[str] = Query(None),
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    if not filename:
        raise InvalidInputError("Thiếu tên tài liệu cần xóa")
    return await _do_delete_document(filename, rag_pipeline, partition=partition)
