"""
Find where an evidence passage sits inside its original document, so the UI can show it in place.
"""

import base64
import html
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf

from src.ingestion.loader import DocumentLoader

# DocumentLoader nối bảng dạng Markdown vào cuối trang sau nhãn này; phần đó không có trên trang gốc.
TABLE_MARKER = "[BẢNG BIỂU DỮ LIỆU]:"
CONTEXT_CHARS = 1500


def _compact(text: str) -> str:
    """Drop all whitespace: the loader reflows spaces and newlines, the characters stay the same."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def _plain(text: str) -> str:
    """Compact text without Markdown styling marks, which only the extracted table contains."""
    return re.sub(r"[`*_~\\]", "", _compact(text))


def _text_rects(page: pymupdf.Page, passage: str) -> List[pymupdf.Rect]:
    """One rectangle per text line covered by the passage."""
    target = _compact(passage.split(TABLE_MARKER)[0])
    if not target:
        return []

    words = page.get_text("words")
    joined = ""
    spans = []
    for w in words:
        text = _compact(w[4])
        spans.append((len(joined), len(joined) + len(text)))
        joined += text

    start = joined.find(target)
    if start < 0:
        return []
    end = start + len(target)

    lines: Dict[Any, pymupdf.Rect] = {}
    for w, (a, b) in zip(words, spans):
        if a < end and b > start:
            rect = pymupdf.Rect(w[:4])
            key = (w[5], w[6])
            lines[key] = lines[key] | rect if key in lines else rect

    return list(lines.values())


def _table_rects(page: pymupdf.Page, passage: str) -> List[pymupdf.Rect]:
    """One rectangle per table row whose cells mostly appear in a Markdown table passage."""
    markdown = html.unescape(re.sub(r"<br\s*/?>", "", passage.split(TABLE_MARKER)[-1]))
    if "|" not in markdown:
        return []
    target = _plain(markdown)

    rects = []
    for table in page.find_tables().tables:
        for row, cells in zip(table.rows, table.extract()):
            texts = [t for t in (_plain(c or "") for c in cells) if t]
            total = sum(map(len, texts))
            if total and sum(len(t) for t in texts if t in target) >= 0.6 * total:
                rects.append(pymupdf.Rect(row.bbox))
    return rects


def _relative(page: pymupdf.Page, rects: List[pymupdf.Rect]) -> List[List[float]]:
    """Convert to [x, y, width, height] as fractions of the displayed page."""
    width, height = page.rect.width, page.rect.height
    result = []
    for rect in rects:
        r = rect * page.rotation_matrix
        r.normalize()
        result.append([
            round(r.x0 / width, 4),
            round(r.y0 / height, 4),
            round(r.width / width, 4),
            round(r.height / height, 4),
        ])
    return result


def locate_in_pdf(path: Path, page_number: Optional[int], passage: str) -> Dict[str, Any]:
    with pymupdf.open(str(path)) as doc:
        index = min(max((page_number or 1) - 1, 0), doc.page_count - 1)
        page = doc[index]
        zoom = min(2.0, 1600 / page.rect.width)
        image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
        rects = _relative(page, _text_rects(page, passage) or _table_rects(page, passage))
        return {
            "kind": "pdf",
            "found": bool(rects),
            "page": index + 1,
            "page_count": doc.page_count,
            "image": "data:image/png;base64," + base64.b64encode(image).decode("ascii"),
            "rects": rects,
        }


def locate_in_text(path: Path, loader: DocumentLoader, passage: str) -> Dict[str, Any]:
    pages = loader.load_file(path)
    content = pages[0]["content"] if pages else ""
    start = content.find(passage)
    if start < 0:
        return {"kind": "text", "found": False, "match": passage}
    end = start + len(passage)
    return {
        "kind": "text",
        "found": True,
        "before": content[max(0, start - CONTEXT_CHARS):start],
        "match": passage,
        "after": content[end:end + CONTEXT_CHARS],
        "position_percent": round(100 * start / len(content)),
    }
