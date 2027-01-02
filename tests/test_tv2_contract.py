"""Exercise the TV2 Python interface and the existing web response independently."""
import unittest
from unittest.mock import Mock, patch

from src.generation.llm_client import LLMClient
from src.pipeline import RagPipeline
from src.retrieval.bm25_search import BM25Retriever
from src.retrieval.post_processing import clean_and_normalize_query
from src.retrieval.reranker import RerankerEngine
from src.schemas import Chunk


def chunk(i, text="BK7319", part="A"):
    return Chunk(id=str(i), content=text, source="test.pdf", page=i,
                 partition=part, score=0.8)


def pipeline():
    p = RagPipeline.__new__(RagPipeline)
    p.top_k, p.similarity_threshold = 3, 0.5
    p.vector_top_k, p.bm25_top_k, p.rrf_top_n = 15, 15, 10
    p.embedding_engine, p.vector_store, p.bm25_retriever = Mock(), Mock(), Mock()
    p.vector_store.search.return_value = [chunk(i) for i in range(1, 5)]
    p.bm25_retriever.search.return_value = []
    p.reranker = RerankerEngine()
    p.reranker._model = Mock()
    p.reranker._model.predict.return_value = [0.9, 0.4, 0.2, 0.1]
    p.llm_client = Mock()
    p.llm_client.generate_response.return_value = ("OK [1]", "mock")
    return p


class TestTV2Contract(unittest.TestCase):
    def test_partition_contexts_and_timing(self):
        p = pipeline()
        with patch("src.pipeline.time.perf_counter", side_effect=[2.0, 2.137]):
            r = p.query("BK7319", "A")
        for retriever in (p.vector_store, p.bm25_retriever):
            self.assertEqual(retriever.search.call_args.kwargs["partition"], "A")
        self.assertEqual((r.partition_used, r.latency_ms), ("A", 137))
        self.assertEqual((r.dense_count, r.sparse_count, r.filtered_count), (4, 0, 3))
        self.assertEqual([c.id for c in r.contexts], ["1", "3", "2"])
        self.assertEqual([c.page for c in r.contexts], [e.page for e in r.evidences])
        self.assertEqual([e.citation_id for e in r.evidences], [1, 2, 3])
        self.assertEqual(r.evidences[0].score, 0.9)
        data = r.model_dump()
        self.assertEqual(data["latency_seconds"], 0.137)
        self.assertEqual(len(data["evidences"]), 3)
        self.assertNotIn("contexts", data)
        self.assertNotIn("latency_ms", data)

    def test_legacy_top_k_and_keyword_partition(self):
        p = pipeline()
        a = p.query("BK7319", 2, partition="A")
        b = p.query("BK7319", top_k=2, partition="A")
        self.assertEqual(a.contexts, b.contexts)
        self.assertEqual(len(a.contexts), 2)
        with self.assertRaises(TypeError):
            p.query("BK7319", "A", partition="B")

    def test_empty_and_no_match(self):
        p = pipeline()
        p.vector_store.search.return_value = []
        for q in ["  ", "ZZZ"]:
            r = p.query(q, "A")
            self.assertEqual((r.contexts, r.evidences, r.filtered_count), ([], [], 0))
            self.assertEqual(r.latency_ms, round(1000 * r.latency_seconds))
        p.llm_client.generate_response.assert_not_called()

    def test_lexical_partition_limit_and_identifiers(self):
        bm = BM25Retriever()
        bm.build_index([chunk(i) for i in range(1, 19)] +
                       [chunk(19, part="B"), chunk(20, "clean_and_normalize_query()")])
        hits = bm.search("bk7319", partition="A")
        self.assertEqual(len(hits), 15)
        self.assertTrue(all(c.partition == "A" for c, _ in hits))
        self.assertEqual([c.id for c, _ in bm.search("BK7319", partition="B")], ["19"])
        self.assertEqual(bm.search("clean_and_normalize_query")[0][0].id, "20")
        self.assertEqual(clean_and_normalize_query("  BK7319?? "), "BK7319?")

    def test_index_entry_points(self):
        p = pipeline()
        p.ingest_files = Mock(return_value=1)
        p.ingest_directory = Mock(return_value={"total_chunks": 2})
        self.assertEqual(p.ingest_file("a.pdf"), 1)
        p.ingest_files.assert_called_once_with(["a.pdf"], append=True)
        self.assertEqual(p.rebuild_index("raw")["total_chunks"], 2)
        p.ingest_directory.assert_called_once_with("raw", incremental=False)

    def test_rerank_default_and_no_key(self):
        p = pipeline()
        pairs = p.reranker.rerank("BK7319", [chunk(i) for i in range(1, 5)])
        self.assertEqual(len(pairs), 3)
        answer, model = LLMClient(gemini_api_key="").generate_answer(
            "BK7319", context_chunks_for_fallback=[chunk(2, "47 giây")])
        self.assertIn("47 giây", answer)
        self.assertIn("[1]", answer)
        self.assertIn("Extractive-Fallback", model)
