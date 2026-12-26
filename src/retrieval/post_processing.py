"""
Post-processing module: Relevance Filtering & Reciprocal Rank Fusion (RRF).
Clean and streamlined implementation preserving core RAG mapping F : (D, q) -> (a, E).
"""

import re
import unicodedata
from typing import List
from src.schemas import Chunk
from src.config import SIMILARITY_THRESHOLD


def clean_and_normalize_query(query: str) -> str:
    """
    Chuẩn hóa làm sạch câu hỏi đầu vào trước khi nhúng vector:
    1. Chuẩn hóa Unicode NFC (tương thích toàn diện tiếng Việt).
    2. Dọn dẹp khoảng trắng thừa, tab, xuống dòng.
    3. Loại bỏ dấu câu vô nghĩa ở đầu câu.
    4. Rút gọn dấu câu lặp lại liên tiếp ở cuối câu (ví dụ '???' -> '?').
    """
    if not query:
        return ""

    # 1. Unicode NFC
    q = unicodedata.normalize("NFC", query)

    # 2. Xóa khoảng trắng thừa và ký tự điều khiển
    q = re.sub(r"[\r\n\t]+", " ", q)
    q = re.sub(r"\s+", " ", q).strip()

    # 3. Xóa dấu câu vô nghĩa ở đầu câu
    q = re.sub(r"^[\.\,\;\:\?\!\-\_\=\+\*\/\\\s]+", "", q).strip()

    # 4. Rút gọn dấu câu lặp lại liên tiếp ở cuối câu
    q = re.sub(r"\?+", "?", q)
    q = re.sub(r"\!+", "!", q)
    q = re.sub(r"\.+", ".", q)

    return q


def filter_and_reorder_contexts(
    retrieved_chunks: List[Chunk],
    threshold: float = SIMILARITY_THRESHOLD,
) -> List[Chunk]:
    """
    1. Lọc ngưỡng tương quan tau >= 0.50 để loại bỏ các chunk rác / nhiễu.
    2. Sắp xếp giảm dần theo điểm tương quan (Top-1 có điểm cao nhất).
    """
    if not retrieved_chunks:
        return []

    # 1. Lọc ngưỡng tương quan tau >= threshold
    valid_chunks = [c for c in retrieved_chunks if (c.score is not None and c.score >= threshold)]
    if not valid_chunks:
        return []

    # 2. Sắp xếp giảm dần theo điểm tương đồng cosine (cao nhất đứng đầu)
    valid_chunks.sort(key=lambda x: (x.score if x.score is not None else 0.0), reverse=True)
    return valid_chunks


def reorder_for_prompt(ranked_chunks: List[Chunk]) -> List[Chunk]:
    """Đặt hai đoạn tốt nhất ở hai đầu ngữ cảnh sau khi đã xếp hạng lại.

    Với ba đoạn, thứ tự hạng là 1, 3, 2. Với một hoặc hai đoạn, giữ nguyên.
    """
    left = ranked_chunks[::2]
    right = ranked_chunks[1::2]
    return left + right[::-1]


def reciprocal_rank_fusion(
    dense_results: List[Chunk],
    sparse_results: List[Chunk],
    k_rrf: int = 60,
    top_n: int = 10,
) -> List[Chunk]:
    """
    Combines dense HNSW ranking and sparse BM25 ranking via Reciprocal Rank Fusion:
    RRF(d) = sum(1 / (k_rrf + rank_m(d)))
    Takes lists of Chunk objects (pre-sorted by their respective retrieval scores).
    Returns top_n unique chunks sorted by fused RRF score.
    """
    rrf_scores = {}
    chunk_map = {}

    for rank, chunk in enumerate(dense_results, start=1):
        chunk_map[chunk.id] = chunk
        rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + (1.0 / (k_rrf + rank))

    for rank, chunk in enumerate(sparse_results, start=1):
        chunk_map[chunk.id] = chunk
        rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + (1.0 / (k_rrf + rank))

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    return [chunk_map[cid] for cid in sorted_ids[:top_n]]
