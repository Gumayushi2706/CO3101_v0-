# Hệ thống Hỏi - Đáp Tài liệu Cá nhân dựa trên RAG (CO3101)

Hệ thống hỏi - đáp tài liệu tiếng Việt & song ngữ (`PDF`, `DOCX`, `TXT`) sử dụng **Hybrid Search** (`BGE-M3` + `Qdrant HNSW` + `BM25Okapi` + `Underthesea`), dung hợp **RRF**, tái xếp hạng **Cross-Encoder**, sinh câu trả lời chống ảo giác với **Google Gemini** và phục vụ qua **FastAPI + Web SPA**.

---

## 1. Chạy thử nhanh (Quick Start)

> **Yêu cầu:** Python **3.10 – 3.13**.  
> **Lưu ý lần đầu chạy:** Hệ thống tự tải `BAAI/bge-m3` và `BAAI/bge-reranker-v2-m3` từ HuggingFace (các lần sau chạy từ bộ nhớ đệm).

### Bước 1: Tạo môi trường ảo & cài đặt thư viện

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình API Key
Tạo tệp `.env` từ `.env.example` và điền khóa Google Gemini:
```env
GEMINI_API_KEY=your_gemini_api_key_here
LLM_MODEL_NAME=gemini-flash-lite-latest
```
*(Nếu chưa có `GEMINI_API_KEY`, hệ thống tự chuyển sang chế độ `Extractive-Fallback` trích đoạn trực tiếp).*

### Bước 3: Khởi chạy Web App
```powershell
uvicorn src.ui.server:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại:
- **Giao diện Web:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

| Tab | Chức năng chính |
|---|---|
| **Hỏi đáp** | Đặt câu hỏi, chọn phân vùng; bấm trích dẫn `[1]`, `[2]`, `[3]` để xem đoạn gốc và tô vàng vị trí trên trang PDF; xem lại lịch sử trò chuyện |
| **Tài liệu** | Tạo/xóa phân vùng, bấm chọn tải lên tệp PDF/DOCX/TXT, tìm kiếm và xóa tài liệu |
| **Cấu hình** | Chỉnh kích thước đoạn, độ chồng lấp và nạp/lập lại chỉ mục |

### Kiểm thử (tùy chọn)
```bash
python tests/test_optimizations.py   # Kiểm thử 8 thành phần RAG cốt lõi
pytest tests/test_api.py             # Kiểm thử 13 API routes (dùng mock)
```

---

## 2. Luồng xử lý chính (5-Step Hybrid RAG)

1. **Nạp liệu & Phân đoạn:** Đọc `PDF` (PyMuPDF + bảng biểu Markdown), `DOCX`, `TXT`; chuẩn hóa Unicode `NFC`; cắt đoạn chồng lấn (`chunk_size=900`, `chunk_overlap=100`).
2. **Truy hồi lai:** Kết hợp tìm kiếm ngữ nghĩa (`BAAI/bge-m3` + Qdrant HNSW, lọc $\tau \ge 0.50$) và từ khóa tiếng Việt (`BM25Okapi` + `underthesea`), mỗi nhánh lấy Top-15 theo phân vùng.
3. **Dung hợp & Tái xếp hạng:** Gộp bằng RRF ($k=60$) lấy Top-10, chấm lại bằng `BAAI/bge-reranker-v2-m3` chọn Top-3 và sắp xếp chống *Lost-in-the-Middle*.
4. **Sinh câu trả lời:** Đưa Top-3 bằng chứng vào **Google Gemini** (`temperature=0.1`) với prompt chống ảo giác và gắn nhãn trích dẫn `[1]`, `[2]`, `[3]`.

---

## 3. Cấu trúc thư mục

```text
CO3101/
├── data/raw/                  # Tài liệu nguồn (PDF, DOCX, TXT) theo từng phân vùng
├── storage/qdrant/            # Cơ sở dữ liệu vector Qdrant Embedded
├── src/
│   ├── config.py              # Tham số cấu hình & biến môi trường (.env)
│   ├── schemas.py             # Pydantic v2 Request/Response Contracts
│   ├── pipeline.py            # RagPipeline điều phối Ingestion & Query
│   ├── ingestion/             # loader.py, chunker.py
│   ├── retrieval/             # embedding.py, qdrant_store.py, bm25_search.py, post_processing.py, reranker.py
│   ├── generation/            # llm_client.py (Google GenAI SDK + Extractive Fallback)
│   └── ui/                    # FastAPI server.py, locator.py, storage.py, routers/, static/
├── tests/                     # test_optimizations.py, test_api.py, test_tv2_*.py
├── requirements.txt
└── .env.example
```
