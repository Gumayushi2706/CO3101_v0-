"""
Kiểm thử 13 API route của lớp FastAPI bằng Qdrant thật trong thư mục tạm.
Mô hình nhúng, reranker và LLM được thay bằng bản giả nên chạy nhanh, không cần tải mô hình.

Chạy: pytest tests/test_api.py
"""

import hashlib
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.pipeline as pipeline_module
from src.generation.llm_client import LLMClient
from src.retrieval.qdrant_store import QdrantVectorStore
from src.ui import storage
from src.ui.server import app


class FakeEmbedding:
    dimension = 32

    def embed_texts(self, texts, batch_size=32):
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def embed_query(self, query):
        return self.embed_texts([query])


class FakeReranker:
    def rerank(self, query, candidates, top_k=3):
        return [(c, 0.9 - i / 10) for i, c in enumerate(candidates[:top_k])]


@pytest.fixture
def client(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(storage, "RAW_DATA_DIR", raw)
    monkeypatch.setattr(
        pipeline_module,
        "QdrantVectorStore",
        partial(QdrantVectorStore, storage_path=tmp_path / "qdrant"),
    )
    monkeypatch.setattr(pipeline_module, "RerankerEngine", FakeReranker)
    pipeline = pipeline_module.RagPipeline(
        embedding_engine=FakeEmbedding(), llm_client=LLMClient(gemini_api_key="")
    )
    app.state.rag_pipeline = pipeline
    # Không dùng "with TestClient": lifespan thật sẽ nạp mô hình và mở kho Qdrant thật.
    yield TestClient(app)
    app.state.rag_pipeline = None
    pipeline.vector_store.client.close()


def upload(client, name="a.txt", content="Đồ án tổng hợp CO3101", partition="default"):
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    return client.post(
        "/api/documents/upload",
        files=[("files", (name, data))],
        data={"partition": partition},
    )


def doc_keys(client):
    return {
        (d["partition"], d["name"]): d["is_indexed"]
        for d in client.get("/api/documents").json()["documents"]
    }


def test_index_page_and_static(client):
    assert "Hỏi đáp tài liệu" in client.get("/").text
    for path in ("app.js", "styles.css", "logo.png", "vendor/marked.min.js", "vendor/purify.min.js"):
        assert client.get(f"/static/{path}").status_code == 200


def test_pipeline_not_ready(client):
    app.state.rag_pipeline, saved = None, app.state.rag_pipeline
    res = client.get("/api/stats")
    app.state.rag_pipeline = saved
    assert res.status_code == 503
    assert res.json()["error"]["code"] == "PIPELINE_NOT_READY"


def test_upload_list_query_delete(client):
    res = upload(client)
    assert res.status_code == 200
    assert res.json()["new_chunks"] == 1
    assert doc_keys(client) == {("default", "a.txt"): True}

    answer = client.post("/api/query", json={"question": "CO3101 là gì?"}).json()
    assert answer["evidences"][0]["source"] == "a.txt"
    assert answer["evidences"][0]["citation_id"] == 1

    assert client.delete("/api/documents/a.txt?partition=default").json()["removed_chunks"] == 1
    assert client.delete("/api/documents/a.txt?partition=default").status_code == 404
    stats = client.get("/api/stats").json()
    assert (stats["raw_files_count"], stats["vector_count"], stats["bm25_count"]) == (0, 0, 0)


def test_delete_by_query_param(client):
    upload(client)
    assert client.delete("/api/documents").status_code == 400
    assert client.delete("/api/documents", params={"filename": "a.txt"}).status_code == 200


def test_pdf_keeps_page_number(client):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Intro page")
    doc.new_page().insert_text((72, 72), "Qdrant stores vectors")
    assert upload(client, "b.pdf", doc.tobytes()).json()["new_chunks"] == 2
    evidences = client.post("/api/query", json={"question": "qdrant"}).json()["evidences"]
    assert evidences[0]["page"] == 2


def locate(client, **body):
    return client.post("/api/documents/locate", json=body)


def test_locate_passage_in_pdf(client):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Intro page")
    doc.new_page().insert_text((72, 400), ["First line here", "Second line here"])
    upload(client, "b.pdf", doc.tobytes())
    ev = client.post("/api/query", json={"question": "second"}).json()["evidences"][0]

    res = locate(client, filename="b.pdf", page=ev["page"], text=ev["chunk"]).json()
    assert (res["kind"], res["found"], res["page"], res["page_count"]) == ("pdf", True, 2, 2)
    assert res["image"].startswith("data:image/png;base64,")
    assert len(res["rects"]) == 2
    x, y, w, h = res["rects"][0]
    assert abs(x - 72 / 595) < 0.01 and 0.45 < y < 0.48 and w > 0 and h > 0

    missing = locate(client, filename="b.pdf", page=2, text="không có trong trang").json()
    assert (missing["found"], missing["rects"]) == (False, [])


def test_locate_passage_in_pdf_table(client):
    doc = pymupdf.open()
    page = doc.new_page()
    rows = [("Tham so", "Gia tri"), ("chunk_size", "900"), ("chunk_overlap", "100")]
    for r, cells in enumerate(rows):
        for c, text in enumerate(cells):
            box = pymupdf.Rect(72 + c * 150, 100 + r * 30, 222 + c * 150, 130 + r * 30)
            page.draw_rect(box)
            page.insert_text((box.x0 + 5, box.y0 + 20), text)
    upload(client, "bang.pdf", doc.tobytes())
    res = locate(client, filename="bang.pdf", page=1, text="|chunk_size|900|").json()
    assert (res["found"], len(res["rects"])) == (True, 1)
    assert abs(res["rects"][0][1] - 130 / 842) < 0.01


def test_locate_passage_in_text(client):
    content = " ".join(f"Câu số {i} của tài liệu." for i in range(200))
    upload(client, content=content)
    passage = content[2000:2500]
    res = locate(client, filename="a.txt", text=passage).json()
    assert (res["kind"], res["found"], res["match"]) == ("text", True, passage)
    assert res["before"] + res["match"] + res["after"] in content
    assert 30 < res["position_percent"] < 60
    assert locate(client, filename="a.txt", text="đã bị thay").json()["found"] is False


def test_locate_rejects_unknown_or_outside_files(client):
    (storage.RAW_DATA_DIR.parent / "bi_mat.txt").write_text("x", encoding="utf-8")
    assert locate(client, filename="khong_co.pdf", text="x").status_code == 404
    assert locate(client, filename="../bi_mat.txt", text="x").status_code == 404
    assert locate(client, filename="bi_mat.txt", partition="..", text="x").status_code == 400


def test_reupload_replaces_old_content(client):
    upload(client, content="noi dung cu")
    upload(client, content="noi dung moi")
    evidences = client.post("/api/query", json={"question": "noi dung"}).json()["evidences"]
    assert [e["chunk"] for e in evidences] == ["noi dung moi"]


def test_same_filename_in_two_partitions(client):
    client.post("/api/partitions", json={"name": "Mạng"})
    upload(client, content="ban mac dinh")
    assert upload(client, content="ban cua mang", partition="Mạng").json()["new_chunks"] == 1
    assert doc_keys(client) == {("default", "a.txt"): True, ("Mạng", "a.txt"): True}

    # Không chỉ rõ phân vùng thì không được đoán.
    assert client.delete("/api/documents/a.txt").status_code == 400
    assert client.delete("/api/documents/a.txt", params={"partition": "Mạng"}).status_code == 200
    # Xóa lại không được lấn sang tệp trùng tên ở phân vùng khác.
    assert client.delete("/api/documents/a.txt", params={"partition": "Mạng"}).status_code == 404
    assert doc_keys(client) == {("default", "a.txt"): True}


def test_query_limited_to_partition(client):
    upload(client, "a.txt", "python co ban")
    upload(client, "b.txt", "python nang cao", partition="Nâng cao")
    res = client.post("/api/query", json={"question": "python", "partition": "Nâng cao"}).json()
    assert {e["source"] for e in res["evidences"]} == {"b.txt"}
    assert client.post("/api/query", json={"question": "  "}).status_code == 400


@pytest.mark.parametrize(
    "name, content", [("x.exe", b"MZ"), ("rong.txt", b"  "), ("hong.pdf", b"khong phai pdf")]
)
def test_bad_upload_leaves_nothing_behind(client, name, content):
    assert upload(client, name, content).status_code == 400
    assert list(storage.RAW_DATA_DIR.iterdir()) == []


def test_corrupt_reupload_keeps_old_document(client):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Good content")
    upload(client, "b.pdf", doc.tobytes())
    assert upload(client, "b.pdf", b"hong").status_code == 400
    assert doc_keys(client) == {("default", "b.pdf"): True}
    assert client.get("/api/stats").json()["vector_count"] == 1


def test_partial_upload_reports_failed_files(client):
    res = client.post(
        "/api/documents/upload", files=[("files", ("ok.txt", b"abc")), ("files", ("no.exe", b"x"))]
    ).json()
    assert res["status"] == "partial"
    assert res["uploaded_files"] == ["ok.txt"]
    assert res["failed_files"][0]["name"] == "no.exe"


def test_partition_lifecycle(client):
    assert client.post("/api/partitions", json={"name": "Mạng"}).status_code == 200
    assert client.post("/api/partitions", json={"name": "mạng"}).status_code == 409
    upload(client, partition="Mạng")
    parts = {p["id"]: p for p in client.get("/api/partitions").json()["partitions"]}
    assert list(parts) == ["all", "default", "Mạng"]
    assert (parts["Mạng"]["file_count"], parts["Mạng"]["vector_count"]) == (1, 1)

    assert client.delete("/api/partitions/Mạng").json()["removed_chunks"] == 1
    assert client.delete("/api/partitions/Mạng").status_code == 404
    assert client.delete("/api/partitions/default").status_code == 400


@pytest.mark.parametrize("name", ["..", "../x", "a\\b", "raw", "x" * 61, "", "cuối."])
def test_invalid_partition_names(client, name):
    assert client.post("/api/partitions", json={"name": name}).status_code == 400


def test_cannot_escape_data_folder(client):
    outside = storage.RAW_DATA_DIR.parent / "quan_trong.txt"
    outside.write_text("giữ lại", encoding="utf-8")
    assert upload(client, "h.txt", "x", partition="..").status_code == 400
    assert client.delete("/api/partitions/%2e%2e").status_code in (400, 404, 405)
    assert client.delete("/api/documents/quan_trong.txt", params={"partition": ".."}).status_code == 400
    assert outside.exists()
    assert not (outside.parent / "h.txt").exists()


def test_incremental_and_rebuild(client):
    (storage.RAW_DATA_DIR / "tay.txt").write_text("chép tay vào thư mục", encoding="utf-8")
    assert doc_keys(client) == {("default", "tay.txt"): False}
    res = client.post("/api/index/incremental")
    assert res.status_code == 200
    assert (res.json()["new_files"], res.json()["new_chunks"]) == (1, 1)
    assert client.post("/api/index/incremental").json()["new_files"] == 0
    assert client.post("/api/index/rebuild").json()["chunks_indexed"] == 1


def test_config_update(client):
    before = client.get("/api/stats").json()
    assert client.post("/api/config", json={"chunk_size": 800, "chunk_overlap": 120}).status_code == 200
    after = client.get("/api/stats").json()
    assert (after["chunk_size"], after["chunk_overlap"]) == (800, 120)
    assert after["top_k"] == before["top_k"]
    assert client.post("/api/config", json={"chunk_size": 200, "chunk_overlap": 200}).status_code == 400
    assert client.post("/api/config", json={"chunk_size": 1}).status_code == 422
