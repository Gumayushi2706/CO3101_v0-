"""
Document listing, upload, and deletion endpoints.
"""

import time
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from src.pipeline import RagPipeline
from src.retrieval.qdrant_store import document_key, file_digest
from src.schemas import (
    DeleteDocumentResponse,
    DocumentsListResponse,
    LocateRequest,
    LocateResponse,
    UploadDocumentsResponse,
)
from src.ui import locator, storage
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
    return await run_in_threadpool(_list_documents_sync, partition, rag_pipeline)


def _list_documents_sync(partition: Optional[str], rag_pipeline: RagPipeline) -> dict:
    target_part = None if storage.is_all_partitions(partition) else partition.strip().lower()
    versions = rag_pipeline.vector_store.indexed_versions()
    legacy = {
        document_key(m.get("partition"), m["source"])
        for m in rag_pipeline.vector_store.chunks_metadata
        if not m.get("source_sha256")
    }

    files_data = []
    for part, f in storage.iter_documents():
        if target_part and part.lower() != target_part:
            continue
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
    return {"documents": files_data}


def _store_and_index(
    rag_pipeline: RagPipeline, dest_dir: Path, partition: str, name: str, content: bytes
) -> int:
    """
    Save one file and index it. The content is parsed from a temporary file first, so an unreadable
    upload never replaces a good document nor stays in data/raw to break later indexing runs.
    """
    tmp_path = dest_dir / f".upload-{uuid.uuid4().hex}{Path(name).suffix.lower()}"
    try:
        tmp_path.write_bytes(content)
        # Không "raise ... from exc" ở đây: traceback giữ PyMuPDF mở tệp, Windows sẽ không cho xóa tệp tạm.
        pages = None
        try:
            pages = rag_pipeline.loader.load_file(tmp_path, partition=partition)
        except Exception as exc:
            print(f"[Upload] Không đọc được '{name}': {exc}")
        if pages is None:
            raise InvalidInputError("Tệp bị hỏng hoặc không đúng định dạng")
        if not pages:
            raise InvalidInputError("Không trích được văn bản (tệp rỗng hoặc là bản scan ảnh)")

        final_path = dest_dir / name
        if final_path.exists():
            rag_pipeline.remove_document(name, partition=partition)
        tmp_path.replace(final_path)
    except OSError as exc:
        raise StorageOperationError(f"Không thể lưu tệp: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return rag_pipeline.ingest_files([final_path], append=True)


@router.post("/upload", response_model=UploadDocumentsResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    partition: str = Form("default"),
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    dest_dir, actual_part = storage.resolve_partition(partition)

    uploaded: List[str] = []
    failed: List[dict] = []
    new_chunks = 0
    async with storage.index_lock:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for file in files:
            name = Path((file.filename or "").replace("\\", "/")).name
            if not name or name.startswith("."):
                failed.append({"name": name or "(không tên)", "reason": "Tên tệp không hợp lệ"})
                continue
            if Path(name).suffix.lower() not in storage.SUPPORTED_EXTENSIONS:
                failed.append({"name": name, "reason": "Chỉ hỗ trợ PDF, DOCX và TXT"})
                continue
            try:
                new_chunks += await run_in_threadpool(
                    _store_and_index, rag_pipeline, dest_dir, actual_part, name, await file.read()
                )
                uploaded.append(name)
            except InvalidInputError as exc:
                failed.append({"name": name, "reason": str(exc)})

    if not uploaded:
        if len(failed) == 1:
            raise InvalidInputError(failed[0]["reason"])
        raise InvalidInputError("; ".join(f"{f['name']}: {f['reason']}" for f in failed))

    return {
        "status": "partial" if failed else "success",
        "partition": actual_part,
        "uploaded_files": uploaded,
        "failed_files": failed,
        "new_chunks": new_chunks,
        "total_vectors": rag_pipeline.vector_store.count,
    }


@router.post("/locate", response_model=LocateResponse)
async def locate_passage(
    req: LocateRequest,
    rag_pipeline: RagPipeline = Depends(get_pipeline),
):
    """Show an evidence passage at its place in the original document."""
    folder, _ = storage.resolve_partition(req.partition)
    path = folder / Path(req.filename.replace("\\", "/")).name
    if path not in storage.list_files(folder):
        raise ResourceNotFoundError(f"Tài liệu '{path.name}' không còn trong kho")

    # PyMuPDF không an toàn đa luồng nên không chạy cùng lúc với việc đọc tệp khi lập chỉ mục.
    async with storage.index_lock:
        try:
            if path.suffix.lower() == ".pdf":
                return await run_in_threadpool(locator.locate_in_pdf, path, req.page, req.text)
            return await run_in_threadpool(
                locator.locate_in_text, path, rag_pipeline.loader, req.text
            )
        except Exception as exc:
            raise StorageOperationError(f"Không mở được tài liệu: {exc}") from exc


async def _do_delete_document(
    filename: str,
    rag_pipeline: RagPipeline,
    partition: Optional[str] = None,
):
    safe_name = Path(filename.replace("\\", "/")).name

    if storage.is_all_partitions(partition):
        # Không chỉ rõ phân vùng: chỉ xóa khi tên tệp là duy nhất, tránh xóa nhầm.
        matches = [
            (f, part) for part, f in storage.iter_documents() if f.name.lower() == safe_name.lower()
        ]
        if len(matches) > 1:
            raise InvalidInputError(
                f"'{safe_name}' có trong nhiều phân vùng, hãy chỉ rõ phân vùng cần xóa"
            )
        path, part = matches[0] if matches else (None, None)
    else:
        folder, part = storage.resolve_partition(partition)
        path = folder / safe_name

    async with storage.index_lock:
        file_deleted = False
        if path is not None and path.is_file():
            try:
                path.unlink()
                file_deleted = True
            except OSError as exc:
                raise StorageOperationError(f"Không thể xóa tệp: {exc}") from exc
        removed_chunks = await run_in_threadpool(
            rag_pipeline.remove_document, safe_name, partition=part
        )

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
