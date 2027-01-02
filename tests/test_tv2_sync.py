"""Exercise local Qdrant and BM25 in a temporary folder, without BGE or Gemini."""

import asyncio
from io import BytesIO
from fastapi import UploadFile
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.pipeline import RagPipeline
from src.retrieval.qdrant_store import QdrantVectorStore
from src.ui import storage
from src.ui.exceptions import InvalidInputError, ResourceNotFoundError
from src.ui.routers import documents, system
from src.schemas import IncrementalIndexResponse


class TestTV2Sync(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "raw"
        self.root.mkdir()
        self.storage = Path(temp.name) / "qdrant"
        raw_patch = patch.object(storage, "RAW_DATA_DIR", self.root)
        raw_patch.start()
        self.addCleanup(raw_patch.stop)
        self.embed = Mock(dimension=2)
        self.embed.embed_texts.side_effect = lambda texts: np.tile(
            np.array([[1., 0.]], dtype=np.float32), (len(texts), 1)
        )
        self.open_store()

    def open_store(self):
        store = QdrantVectorStore(storage_path=self.storage, dim=2)
        self.addCleanup(store.client.close)
        with patch("src.pipeline.QdrantVectorStore", return_value=store):
            self.p = RagPipeline(chunk_size=64, chunk_overlap=4,
                                 embedding_engine=self.embed, llm_client=Mock())

    def write(self, part, content, filename="demo.txt"):
        folder = self.root if part == "default" else self.root / part
        folder.mkdir(exist_ok=True)
        path = folder / filename
        path.write_text(content, encoding="utf-8")
        return path

    def check_sync(self):
        store, bm = self.p.vector_store, self.p.bm25_retriever
        self.assertEqual(store.count, bm.count)
        self.assertEqual(len({c.id for c in bm.chunks}), bm.count)
        self.assertCountEqual(
            [(c.id, c.content, c.partition) for c in store.chunks],
            [(c.id, c.content, c.partition) for c in bm.chunks],
        )

    def scan(self, incremental=True):
        result = self.p.ingest_directory(self.root, incremental=incremental)
        self.check_sync()
        return result

    def assert_hits(self, part, word):
        dense = self.p.vector_store.search(np.array([[1., 0.]]), partition=part)
        sparse = self.p.bm25_retriever.search(word, partition=part)
        self.assertEqual([(c.partition, c.content) for c in dense], [(part, word)])
        self.assertEqual([(c.partition, c.content) for c, _ in sparse], [(part, word)])

    def test_same_filename_and_listing(self):
        self.write("A", "alpha")
        self.scan()
        self.write("B", "bravo")
        listing = asyncio.run(documents.list_documents(None, self.p))["documents"]
        self.assertEqual({d["partition"]: d["is_indexed"] for d in listing},
                         {"A": True, "B": False})
        self.assertEqual(self.scan()["total_chunks"], 2)
        self.assert_hits("A", "alpha")
        self.assert_hits("B", "bravo")
        self.assertEqual(self.p.bm25_retriever.search("alpha", partition="B"), [])

    def test_overwrite_shorter_and_empty(self):
        self.write("A", "oldword " * 40)
        self.write("B", "bravo")
        self.assertGreater(self.scan()["total_chunks"], 2)
        self.write("A", "alpha")
        self.assertEqual(self.scan()["total_chunks"], 2)
        self.assertFalse(self.p.bm25_retriever.search("oldword"))
        self.assert_hits("A", "alpha")
        self.write("A", "")
        self.assertEqual(self.scan()["total_chunks"], 1)
        self.assert_hits("B", "bravo")

    def test_restart_same_size_edit_and_no_duplicate(self):
        self.write("A", "alpha")
        self.scan()
        self.p.vector_store.client.close()
        self.open_store()
        self.assertEqual(self.scan()["new_files"], [])
        self.assertEqual(self.embed.embed_texts.call_count, 1)
        self.write("A", "delta")
        self.assertEqual(self.scan()["new_chunks"], 1)
        self.assert_hits("A", "delta")
        self.assertEqual(self.scan()["new_chunks"], 0)

    def test_delete_scoped_and_missing(self):
        b = self.write("B", "bravo")
        root = self.write("default", "delta")
        self.scan()
        delete = documents._do_delete_document
        with self.assertRaises(ResourceNotFoundError):
            asyncio.run(delete("demo.txt", self.p, "A"))
        with self.assertRaises(InvalidInputError):
            asyncio.run(delete("demo.txt", self.p, "all"))
        with self.assertRaises(InvalidInputError):
            asyncio.run(delete("demo.txt", self.p))
        self.assertTrue(root.exists() and b.exists())
        self.assertEqual(asyncio.run(delete("demo.txt", self.p, "default"))["removed_chunks"], 1)
        self.assertFalse(root.exists())
        self.assertTrue(b.exists())
        self.assert_hits("B", "bravo")
        self.check_sync()
        self.assertEqual(self.p.remove_partition("B"), 1)
        self.check_sync()
        self.assertEqual(self.p.bm25_retriever.count, 0)

    def test_embedding_failure_preserves_old_version(self):
        self.write("A", "alpha")
        self.scan()
        self.write("A", "delta")
        with patch.object(self.embed, "embed_texts", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                self.scan()
        self.assert_hits("A", "alpha")
        self.check_sync()
        self.assertEqual(self.scan()["total_chunks"], 1)
        self.assert_hits("A", "delta")

    def test_direct_append_and_rebuild(self):
        a = self.write("A", "alpha")
        b = self.write("B", "bravo")
        for path in (a, b, a):
            self.p.ingest_files([path], append=True)
            self.check_sync()
        self.assertEqual(self.p.vector_store.count, 2)
        a.unlink()
        self.assertEqual(self.scan(incremental=False)["total_chunks"], 1)
        self.assert_hits("B", "bravo")
        b.unlink()
        self.assertEqual(self.scan(incremental=False)["total_chunks"], 0)

    def test_incremental_api_counts_files(self):
        self.write("A", "alpha")
        self.write("B", "bravo")
        for n in (2, 0):
            result = asyncio.run(system.incremental_index(self.p))
            response = IncrementalIndexResponse(**result)
            self.assertEqual(response.new_files, n)
            self.assertEqual(response.new_chunks, n)
            self.assertEqual(response.total_vectors, 2)
            self.check_sync()

    def test_upgrade_old_payload_once(self):
        f = self.write("A", "alpha")
        store = self.p.vector_store
        legacy = self.p.chunker.chunk_documents(self.p.loader.load_file(f))
        store.add_chunks(legacy, np.array([[1., 0.]]))
        self.assertEqual(self.scan()["new_chunks"], 1)
        self.assertEqual(self.scan()["new_chunks"], 0)
        self.assert_hits("A", "alpha")

    def test_retry_incomplete_batch(self):
        self.write("A", "alpha " * 1500)
        client = self.p.vector_store.client
        original = client.upsert

        def interrupted(**kwargs):
            if self.p.vector_store.count:
                raise RuntimeError("interrupted")
            return original(**kwargs)

        with patch.object(client, "upsert", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.scan()
        self.check_sync()
        self.assertEqual(self.p.vector_store.count, 128)
        self.assertGreater(self.scan()["new_chunks"], 128)
        self.assertEqual(self.scan()["new_chunks"], 0)

    def test_upload_and_delete_one_copy(self):
        for part, text in [("A", b"alpha"), ("B", b"bravo"), ("A", b"delta")]:
            with BytesIO(text) as stream:
                upload = UploadFile(filename="demo.txt", file=stream)
                result = asyncio.run(documents.upload_documents([upload], part, self.p))
            self.assertEqual(result["new_chunks"], 1)
            self.check_sync()
        self.assert_hits("A", "delta")
        self.assert_hits("B", "bravo")
        result = asyncio.run(documents._do_delete_document("demo.txt", self.p, "A"))
        self.assertEqual(result["removed_chunks"], 1)
        self.assertFalse((self.root / "A" / "demo.txt").exists())
        self.assertTrue((self.root / "B" / "demo.txt").is_file())
        self.assert_hits("B", "bravo")
        self.check_sync()

    def test_underscore_names_cannot_collide(self):
        self.write("A_B", "alpha", "C.txt")
        self.write("A", "bravo", "B_C.txt")
        self.assertEqual(self.scan()["total_chunks"], 2)
        self.assert_hits("A_B", "alpha")
        self.assert_hits("A", "bravo")


if __name__ == "__main__":
    unittest.main()
