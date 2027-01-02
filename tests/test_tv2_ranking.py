"""Kiểm tra xếp hạng và trích dẫn mà không cần tải model hay gọi Gemini."""

import unittest
from unittest.mock import Mock

from src.pipeline import RagPipeline, clean_and_normalize_query
from src.retrieval.post_processing import (
    filter_and_reorder_contexts,
    reciprocal_rank_fusion,
    reorder_for_prompt,
)
from src.retrieval.reranker import RerankerEngine
from src.schemas import Chunk


def sample_chunks():
    return [
        Chunk(id=str(i), content=f"Text {i}", source="test.pdf", page=i, score=score)
        for i, score in enumerate([0.99, 0.90, 0.80, 0.50, 0.49], start=1)
    ]


class TestTV2Ranking(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(clean_and_normalize_query(" ... BK7319\t  lỗi??? "), "BK7319 lỗi?")

    def test_cosine_before_rrf(self):
        result = filter_and_reorder_contexts(sample_chunks()[::-1], threshold=0.50)
        self.assertEqual([c.page for c in result], [1, 2, 3, 4])

    def test_rrf_merges_ids_and_truncates(self):
        a, b, c = sample_chunks()[:3]
        dense, sparse = [a, b, c], [b.model_copy()]
        for limit, expected in [(3, ["2", "1", "3"]), (2, ["2", "1"])]:
            result = reciprocal_rank_fusion(dense, sparse, k_rrf=60, top_n=limit)
            self.assertEqual([item.id for item in result], expected)

    def test_context_edges(self):
        chunks = sample_chunks()
        for n, expected in enumerate([[], [1], [1, 2], [1, 3, 2]]):
            result = reorder_for_prompt(chunks[:n])
            self.assertEqual([c.page for c in result], expected)

    def test_pipeline_citations_and_limit(self):
        # Tránh mở kho Qdrant thật. Chỉ mô phỏng các dịch vụ và điểm dự đoán.
        p = RagPipeline.__new__(RagPipeline)
        p.top_k, p.similarity_threshold = 3, 0.50
        p.vector_top_k, p.bm25_top_k, p.rrf_top_n = 15, 15, 10
        p.embedding_engine, p.vector_store, p.bm25_retriever = Mock(), Mock(), Mock()
        chunks = sample_chunks()[:4]
        p.vector_store.search.return_value = chunks
        p.bm25_retriever.search.return_value = []
        p.reranker = RerankerEngine()
        p.reranker._model = Mock()
        p.reranker._model.predict.return_value = [0.6, 0.9, 0.8, 0.1]
        p.llm_client = Mock()
        p.llm_client.generate_response.return_value = ("OK", "mock")

        for k, pages in [(1, [2]), (2, [2, 3]), (None, [2, 1, 3]), (20, [2, 1, 3])]:
            with self.subTest(top_k=k):
                result = p.query("test", top_k=k)
                self.assertEqual(result.filtered_count, len(pages))
                self.assertEqual([ev.page for ev in result.evidences], pages)
                prompt = p.llm_client.generate_response.call_args.kwargs["prompt"]
                blocks = prompt.split("--- [ĐOẠN TRÍCH #")[1:]
                self.assertEqual(len(blocks), len(pages))
                for i, ev in enumerate(result.evidences, start=1):
                    self.assertEqual(ev.citation_id, i)
                    self.assertEqual(ev.chunk, f"Text {ev.page}")
                    self.assertTrue(blocks[i - 1].startswith(f"{i}]"))
                    self.assertIn(f"Trang {ev.page} |", blocks[i - 1])
                    self.assertIn(ev.chunk, blocks[i - 1])
                self.assertEqual(chunks, sample_chunks()[:4])


if __name__ == "__main__":
    unittest.main()
