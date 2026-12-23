# Hệ thống Hỏi - Đáp trên Tài liệu dựa trên RAG (CO3101)

Hệ thống hỏi - đáp tài liệu tiếng Việt & song ngữ (`PDF`, `DOCX`, `TXT`) sử dụng **Hybrid Search** (`BGE-M3` + `Qdrant HNSW` + `BM25Okapi` + `Underthesea`), dung hợp **RRF**, tái xếp hạng **Cross-Encoder**, sinh câu trả lời chống ảo giác với **Google Gemini (`gemini-3.8-flash`)** và phục vụ qua **FastAPI + Web SPA**.

---

## 🚀 1. Chạy thử nhanh (Quick Start)

> **Yêu cầu:** Python **3.10 – 3.13**.  
> **Lưu ý lần đầu chạy:** Hệ thống sẽ tự động tải 2 mô hình `BAAI/bge-m3` và `BAAI/bge-reranker-v2-m3` từ HuggingFace về máy (mất vài phút tùy tốc độ mạng); các lần sau chạy tức thì từ bộ nhớ đệm.

### Bước 1: Tạo môi trường ảo & cài đặt thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Nếu máy cài nhiều phiên bản Python, thay `python` bằng `py -3.13`)*.

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình API Key
Tạo tệp `.env` từ tệp mẫu `.env.example`:
```powershell
# Windows:
copy .env.example .env

# Linux / macOS:
cp .env.example .env
```
Mở `.env` và điền khóa API Google Gemini của bạn:
```env
GEMINI_API_KEY=your_gemini_api_key_here
LLM_MODEL_NAME=gemini-3.8-flash
```
*(Nếu chưa điền `GEMINI_API_KEY`, hệ thống vẫn chạy bình thường ở chế độ `Extractive-Fallback` để kiểm thử truy hồi).*

### Bước 3: Khởi chạy Web App (Khuyên dùng)
```powershell
uvicorn src.ui.server:app --host 127.0.0.1 --port 8000
# hoặc trên Windows nếu không dùng venv: py -3.13 -m uvicorn src.ui.server:app --host 127.0.0.1 --port 8000
```
Sau khi terminal báo `[Server] Sẵn sàng tại http://127.0.0.1:8000`, mở trình duyệt:
- **Giao diện Web Hỏi - Đáp:** `http://127.0.0.1:8000` (kéo thả file PDF/DOCX/TXT vào tab **Tài liệu**, rồi sang tab **Hỏi đáp** đặt câu hỏi).
- **Swagger API Docs:** `http://127.0.0.1:8000/docs` (kiểm thử trực tiếp 13 REST API endpoints).

Giao diện gồm 3 tab:

| Tab | Chức năng |
|---|---|
| **Hỏi đáp** | Đặt câu hỏi, chọn phân vùng cần tìm; bấm số trích dẫn trong câu trả lời để mở đúng đoạn gốc (tệp, trang, độ phù hợp), rồi **Xem vị trí trong tài liệu** để mở trang PDF có tô vàng đoạn đó |
| **Tài liệu** | Tạo/xóa phân vùng, tải lên nhiều tệp kèm tiến độ từng tệp, tìm và xóa tài liệu |
| **Cấu hình** | Chỉnh kích thước đoạn và độ chồng lấp, nạp bổ sung hoặc lập lại chỉ mục, xem thông số hệ thống |

### Bước 4: Chạy kiểm thử (không bắt buộc)
```bash
python tests/test_optimizations.py   # 8 thành phần RAG cốt lõi, dùng mô hình thật

pip install pytest
pytest tests/test_api.py             # 13 API route, dùng mô hình giả nên chạy nhanh
```

---

## ⚙️ 2. Kiến trúc luồng xử lý (5-Step Hybrid RAG)

Hệ thống hiện thực ánh xạ $F : (D, q) \mapsto (a, E)$:

```text
[Tài liệu D] ──> [Loader (PyMuPDF/DOCX/TXT, NFC) & Chunker (900/100)] ──> [Qdrant HNSW & BM25Okapi]
                                                                                     │
[Câu hỏi q] ──> [Chuẩn hóa NFC & Dọn dấu câu]                                       │
      │                                                                              │
      ├──> Dense Search (BGE-M3 + Qdrant HNSW) ──> Top 15 ──> Lọc ngưỡng (tau >= 0.50)┼──┐
      └──> Sparse Search (BM25Okapi + Underthesea) ────────> Top 15 ─────────────────┼──┘
                                                                                     ▼
                                                [Reciprocal Rank Fusion (RRF, k=60)] ──> Top 10
                                                                                     │
                                                                                     ▼
                                                [Cross-Encoder BGE-Reranker-v2-m3] ────> Top 3 (E)
                                                                                     │
                                                                                     ▼
                                                [Google Gemini 3.8 Flash (Closed-World)] ──> (a, E)
```

1. **Tiền xử lý & Phân đoạn:** Chuẩn hóa Unicode NFC, trích xuất bảng biểu PDF sang Markdown Table (PyMuPDF), cắt đoạn theo Sliding Window (`chunk_size=900`, `chunk_overlap=100`, dò lùi 60 ký tự giữ ranh giới câu).
2. **Truy hồi lai (Hybrid Retrieval):** Nhánh Dense (`BAAI/bge-m3`, chuẩn hóa $L_2$, `Qdrant` cấu hình HNSW $M=16, efC=200, efS=50$, lọc theo Payload Filter) lọc theo ngưỡng Cosine $\tau \ge 0.50$; nhánh Sparse dùng `BM25Okapi` kết hợp tách từ tiếng Việt `underthesea`.
3. **Dung hợp RRF & Reranking:** Gộp hai nhánh bằng RRF ($k=60$) lấy Top-10, sau đó dùng Cross-Encoder `BAAI/bge-reranker-v2-m3` (raw score) chọn Top-3 bằng chứng $E$.
4. **Sinh câu trả lời chống ảo giác:** Đưa Top-3 bằng chứng vào `gemini-3.8-flash` (`temperature=0.1`) kèm System Prompt ép chỉ trả lời từ ngữ cảnh và gắn nhãn trích dẫn `[1]`, `[2]`, `[3]`.

---

## 📂 3. Cấu trúc thư mục

```text
CO3101/
├── data/raw/                  # Tài liệu nguồn (PDF, DOCX, TXT) và các thư mục phân vùng con
├── storage/qdrant/            # Cơ sở dữ liệu vector Qdrant lưu trữ cục bộ
├── src/
│   ├── config.py              # Cấu hình tập trung siêu tham số & biến môi trường (.env)
│   ├── schemas.py             # Pydantic v2 Request/Response Contracts
│   ├── pipeline.py            # RagPipeline điều phối Ingestion & 5-Step Query Pipeline
│   ├── ingestion/             # loader.py, chunker.py
│   ├── retrieval/             # embedding.py, qdrant_store.py, bm25_search.py, post_processing.py, reranker.py
│   ├── generation/            # llm_client.py (Google GenAI SDK + Extractive Fallback)
│   └── ui/
│       ├── server.py          # FastAPI app, lifespan, app.state, CORSMiddleware, ServiceError handler
│       ├── dependencies.py    # Depends(get_pipeline)
│       ├── exceptions.py      # Domain exceptions (ServiceError)
│       ├── locator.py         # Tìm vị trí đoạn bằng chứng trong tài liệu gốc
│       ├── storage.py         # Kiểm tra tên phân vùng, liệt kê tệp trong data/raw
│       ├── routers/           # 4 APIRouter: query.py, partitions.py, documents.py, system.py
│       └── static/            # Giao diện Web SPA (index.html, app.js, styles.css, vendor/)
├── tests/                     # test_optimizations.py (RAG cốt lõi), test_api.py (API)
├── requirements.txt
└── .env.example
```

---


