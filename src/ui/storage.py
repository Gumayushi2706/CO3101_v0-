"""
Shared helpers for the document folder (data/raw): partition name validation and file listing.
"""

import asyncio
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from src.config import RAW_DATA_DIR
from src.ingestion.loader import DocumentLoader
from src.ui.exceptions import InvalidInputError

DEFAULT_PARTITION = "default"
DEFAULT_ALIASES = {"", "default", "all", "*", "chung", "tất cả"}
SUPPORTED_EXTENSIONS = DocumentLoader.SUPPORTED_EXTENSIONS

# Các thao tác ghi (tải lên, xóa, lập chỉ mục) phải chạy lần lượt để Qdrant và BM25 luôn khớp nhau.
index_lock = asyncio.Lock()


def is_all_partitions(partition: Optional[str]) -> bool:
    return not partition or partition.strip().lower() in ("", "all", "*", "tất cả")


def validate_partition_name(name: str) -> str:
    """Return the trimmed name, or raise if it cannot be a single safe folder under data/raw."""
    clean = name.strip()
    if not clean:
        raise InvalidInputError("Tên phân vùng không được để trống")
    if (
        len(clean) > 60
        or clean.startswith(".")
        or clean.endswith(".")
        or any(ch in '\\/:*?"<>|' or ord(ch) < 32 for ch in clean)
    ):
        raise InvalidInputError(
            'Tên phân vùng tối đa 60 ký tự, không bắt đầu/kết thúc bằng dấu chấm và không chứa \\ / : * ? " < > |'
        )
    # DocumentLoader coi thư mục "raw" và "data" là phân vùng mặc định.
    if clean.lower() in ("raw", "data"):
        raise InvalidInputError(f"'{clean}' là tên dành riêng, hãy chọn tên khác")
    return clean


def resolve_partition(partition: Optional[str]) -> Tuple[Path, str]:
    """Map a partition name to its (folder, canonical name). Unknown partitions are not created."""
    name = (partition or "").strip()
    if name.lower() in DEFAULT_ALIASES:
        return RAW_DATA_DIR, DEFAULT_PARTITION
    clean = validate_partition_name(name)
    for folder in list_partition_dirs():
        if folder.name.lower() == clean.lower():
            return folder, folder.name
    return RAW_DATA_DIR / clean, clean


def list_partition_dirs() -> List[Path]:
    if not RAW_DATA_DIR.exists():
        return []
    return sorted(
        (d for d in RAW_DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")),
        key=lambda d: d.name.lower(),
    )


def list_files(folder: Path) -> List[Path]:
    """Supported documents directly inside a partition folder."""
    if not folder.exists():
        return []
    return sorted(
        (
            f
            for f in folder.iterdir()
            if f.is_file()
            and not f.name.startswith(".")
            and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda f: f.name.lower(),
    )


def iter_documents() -> Iterator[Tuple[str, Path]]:
    """Yield (partition, file) for every document in data/raw."""
    for f in list_files(RAW_DATA_DIR):
        yield DEFAULT_PARTITION, f
    for d in list_partition_dirs():
        for f in list_files(d):
            yield d.name, f
