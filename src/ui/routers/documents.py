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
    files_data = []
    indexed_sources = rag_pipeline.vector_store.get_indexed_sources()
    target_part = (
        partition.lower()
        if partition and partition.lower() not in ("all", "*", "tất cả")
        else None
    )

    def process_file(f: Path, part: str) -> None:
        if f.is_file() and not f.name.startswith("."):
            stat = f.stat()
            source_key = f"{part.lower()}/{f.name}"
            is_indexed = (
                f.name in indexed_sources
                or str(f) in indexed_sources
                or source_key in indexed_sources
            )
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
        dest_dir = RAW_DATA_DIR / target_part
        actual_part = target_part

    dest_dir.mkdir(parents=True, exist_ok=True)
    uploaded = []
    for file in files:
        if not file.filename or file.filename.startswith("."):
            continue
        file_path = dest_dir / Path(file.filename).name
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

    candidate_paths = []
    if partition and partition.lower() not in ("default", "all"):
        candidate_paths.append(RAW_DATA_DIR / partition / safe_name)
    candidate_paths.append(RAW_DATA_DIR / safe_name)
    if RAW_DATA_DIR.exists():
        for d in RAW_DATA_DIR.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                candidate_paths.append(d / safe_name)

    file_deleted = False
    for p in candidate_paths:
        if p.exists() and p.is_file():
            try:
                p.unlink()
                file_deleted = True
                break
            except Exception as exc:
                raise StorageOperationError(f"Không thể xóa tệp: {exc}") from exc

    removed_chunks = rag_pipeline.remove_document(safe_name, partition=partition)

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
