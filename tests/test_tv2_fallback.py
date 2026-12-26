"""Kiểm thử trích dẫn dự phòng, không gọi dịch vụ ngoài và không sửa .env."""

import unittest
from unittest.mock import Mock, patch

from src.generation.llm_client import LLMClient
from src.pipeline import RagPipeline
from src.schemas import Chunk


@patch("src.generation.llm_client.genai.Client")
class TestTV2Fallback(unittest.TestCase):
    def setUp(self):
        self.client = LLMClient(gemini_api_key="dummy", model_name="test-model")
        self.no_key = LLMClient(gemini_api_key="")
        self.chunks = [
            Chunk(id="a", source="test.pdf", page=1, content="Thư mục đích.", score=0.1),
            Chunk(id="b", source="test.pdf", page=2, content="Chờ 47 giây.", score=0.9),
        ]

    def test_no_key_extracts_best_and_keeps_original_id(self, sdk):
        text, label = self.no_key.generate_response("?", context_chunks_for_fallback=self.chunks)
        self.assertEqual(label, "Extractive-Fallback (No API Key)")
        self.assertIn("API Key", text)
        self.assertIn("GEMINI_API_KEY", text)
        self.assertIn("Chờ 47 giây.", text)
        self.assertTrue(text.endswith("[2]"))
        self.assertNotIn("Thư mục đích.", text)
        sdk.assert_not_called()

    def test_empty_evidence_never_quotes_prompt(self, sdk):
        for chunks in (None, [], [self.chunks[0].model_copy(update={"content": "  "})]):
            text, _ = self.no_key.generate_response("PROMPT_ONLY", context_chunks_for_fallback=chunks)
            self.assertIn("Không có đoạn", text)
            self.assertNotIn("PROMPT_ONLY", text)
            self.assertNotIn("[1]", text)
        sdk.assert_not_called()

    def test_excerpt_is_bounded_and_escapes_embedded_labels(self, sdk):
        item = self.chunks[0].model_copy(update={"content": "<b> [99] " + "từ " * 500})
        text, _ = self.no_key.generate_response("?", context_chunks_for_fallback=[item])
        self.assertNotIn("<b>", text)
        self.assertNotIn("[99]", text)
        self.assertIn("…", text)
        self.assertLess(len(text), 1150)
        self.assertTrue(text.endswith("[1]"))

    def test_transient_api_errors_return_evidence(self, sdk):
        for code in (503, 504):
            with self.subTest(code=code), self.assertLogs("src.generation.llm_client", "WARNING"):
                error = RuntimeError("DETAIL_NOT_FOR_UI")
                error.code = code
                sdk.return_value.models.generate_content.side_effect = error
                text, label = self.client.generate_response("?", context_chunks_for_fallback=self.chunks)
                self.assertEqual(label, f"Extractive-Fallback (HTTP {code})")
                self.assertIn("Chờ 47 giây.", text)
                self.assertTrue(text.endswith("[2]"))
                self.assertNotIn("DETAIL_NOT_FOR_UI", text)

    def test_other_errors_do_not_expose_details(self, sdk):
        error = RuntimeError("DETAIL_NOT_FOR_UI")
        error.code = 403
        sdk.return_value.models.generate_content.side_effect = error
        with self.assertLogs("src.generation.llm_client", "WARNING"):
            text, label = self.client.generate_response("?", context_chunks_for_fallback=self.chunks)
        self.assertNotIn("DETAIL_NOT_FOR_UI", text)
        self.assertEqual(label, "Generation-Error (403)")

    def test_success_and_refusal_are_preserved(self, sdk):
        call = sdk.return_value.models.generate_content
        for answer in ("Chờ 47 giây [2].", "Không đủ thông tin về số lần thử."):
            call.return_value.text = answer
            result = self.client.generate_response("?", context_chunks_for_fallback=self.chunks)
            self.assertEqual(result, (answer, "test-model"))
            self.assertEqual(call.call_args.kwargs["model"], "test-model")

    def test_blank_response_has_no_fake_citation(self, sdk):
        sdk.return_value.models.generate_content.return_value.text = "  "
        text, label = self.client.generate_response("?", context_chunks_for_fallback=self.chunks)
        self.assertEqual(label, "Generation-Error (Empty)")
        self.assertNotIn("[1]", text)

    def test_pipeline_override_without_changing_default_key(self, sdk):
        p = RagPipeline.__new__(RagPipeline)
        p.top_k, p.similarity_threshold = 3, 0.50
        p.vector_top_k, p.bm25_top_k, p.rrf_top_n = 15, 15, 10
        p.embedding_engine, p.vector_store, p.bm25_retriever = Mock(), Mock(), Mock()
        p.vector_store.search.return_value = self.chunks
        p.bm25_retriever.search.return_value = []
        p.reranker = Mock()
        p.reranker.rerank.return_value = [(self.chunks[1], 0.99)]
        p.llm_client = self.client
        result = p.query("Chờ bao lâu?", gemini_key="")
        self.assertEqual(result.model_used, "Extractive-Fallback (No API Key)")
        self.assertEqual(result.evidences[0].page, 2)
        self.assertIn(result.evidences[0].chunk, result.answer)
        self.assertTrue(result.answer.endswith("[1]"))
        self.assertEqual(p.llm_client.gemini_key, "dummy")
        sdk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
