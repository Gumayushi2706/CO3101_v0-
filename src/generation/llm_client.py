"""
LLM Client module for Google Gemini Generation.
CO3101 - Hệ thống Hỏi - Đáp trên tài liệu dựa trên RAG - ĐH Bách Khoa ĐHQG-HCM.
Sử dụng trực tiếp mô hình Google Gemini qua Google GenAI SDK.
"""

import logging
from html import escape
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("google_genai").setLevel(logging.ERROR)
try:
    from google.genai.models import Models
    Models._logged_afc_warning = True
except Exception:
    pass

from typing import Tuple, Optional, List
from google import genai
from google.genai import types

from src.config import (
    GEMINI_API_KEY,
    LLM_MODEL_NAME,
    TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)
from src.schemas import Chunk


SYSTEM_PROMPT_ANTI_HALLUCINATION = """BẠN LÀ MỘT TRỢ LÝ TRÍ TUỆ NHÂN TẠO CHUYÊN TRẢ LỜI CÂU HỎI DỰA TRÊN TÀI LIỆU (RAG ASSISTANT).

HÃY TUÂN THỦ NGHIÊM NGẶT CÁC QUY TẮC SAU:
1. NGUYÊN TẮC TRUNG THỰC TUYỆT ĐỐI: Chỉ được sử dụng duy nhất các thông tin có trong phần [NGỮ CẢNH TÀI LIỆU] được cung cấp dưới đây để trả lời câu hỏi.
2. CHỐNG ẢO GIÁC (ANTI-HALLUCINATION): TUYỆT ĐỐI KHÔNG tự suy diễn, không phỏng đoán, không thêm thắt kiến thức ngoài tài liệu, không sử dụng kiến thức bên ngoài ngữ cảnh.
3. KHÔNG ĐỦ THÔNG TIN: Nếu phần ngữ cảnh không chứa đủ thông tin để trả lời chính xác câu hỏi, bạn PHẢI trả lời rõ ràng: "Dựa trên tài liệu được cung cấp, không có đủ thông tin để trả lời câu hỏi này." và không suy đoán thêm.
4. TRẢ LỜI TRỰC DIỆN, TỰ NHIÊN: Trả lời trực diện, tự nhiên, rõ ràng, mạch lạc vào trọng tâm. Tuyệt đối KHÔNG tự ghi xuất xứ nguồn, không ghi số trang, không thêm dòng chú thích dạng '(Nguồn: ...)' hay '(Theo tài liệu...)' ở cuối câu trả lời.
5. ĐỐI SOÁT MINH BẠCH: Khi khẳng định thông tin từ [ĐOẠN TRÍCH #i], hãy gắn nhãn [i] (ví dụ: [1], [2], hoặc [1, 3] nếu từ nhiều đoạn trích) ở cuối câu hoặc mệnh đề tương ứng để người dùng đối soát.
"""


def format_context_chunks(chunks: List[Chunk]) -> str:
    """Định dạng danh sách các chunk kèm metadata rõ ràng để nhúng vào prompt."""
    if not chunks:
        return "[Không tìm thấy đoạn trích nào đạt ngưỡng tương đồng]"

    formatted_parts = []
    for idx, c in enumerate(chunks):
        page_str = f"Trang {c.page}" if c.page is not None else "Không xác định"
        score_val = c.score if c.score is not None else 0.0
        header = f"--- [ĐOẠN TRÍCH #{idx + 1}] | Nguồn: {c.source} | {page_str} | Độ phù hợp: {score_val:.4f} ---"
        formatted_parts.append(f"{header}\n{c.content}\n")

    return "\n".join(formatted_parts)


def build_rag_prompt(
    question: str,
    context_chunks: List[Chunk],
) -> str:
    """Xây dựng prompt chuẩn mực cho Gemini."""
    context_str = format_context_chunks(context_chunks)

    return f"""[NGỮ CẢNH TÀI LIỆU]:
{context_str}

----------------------------------------
[CÂU HỎI CỦA NGƯỜI DÙNG]:
{question}

----------------------------------------
[YÊU CẦU]:
Hãy đọc kỹ [NGỮ CẢNH TÀI LIỆU] ở trên và trả lời [CÂU HỎI CỦA NGƯỜI DÙNG].
Nhớ tuân thủ nguyên tắc: Không suy diễn ngoài tài liệu, trả lời trung thực và trực diện. Gắn nhãn [i] (ví dụ: [1], [2], [1, 3]) tương ứng với [ĐOẠN TRÍCH #i] khi khẳng định thông tin để đối soát. Tuyệt đối không tự ghi dòng chú thích nguồn hay số trang ở cuối bài.
"""


def extractive_fallback(
    chunks: Optional[List[Chunk]], notice: str, reason: str
) -> Tuple[str, str]:
    """Trích đoạn có điểm cao nhất, giữ số nguồn theo thứ tự trong prompt."""
    best = max(
        ((i, c) for i, c in enumerate(chunks or [], 1) if c.content.strip()),
        key=lambda pair: pair[1].score if pair[1].score is not None else float("-inf"),
        default=None,
    )
    label = f"Extractive-Fallback ({reason})"
    if best is None:
        return f"{notice} Không có đoạn tài liệu để trích dẫn.", label

    citation_id, chunk = best
    text = " ".join(chunk.content.split())
    if len(text) > 900:
        # Cắt tại khoảng trắng gần nhất và đánh dấu phần bị lược bỏ.
        cut = text.rfind(" ", 0, 901)
        text = text[:cut if cut > 0 else 900].rstrip() + "…"

    # Giao diện hiển thị Markdown. Giữ nội dung tài liệu ở dạng văn bản.
    quoted = escape(text, quote=False).translate(str.maketrans({
        "[": "&#91;", "]": "&#93;", "`": "&#96;", "*": "&#42;", "_": "&#95;",
    }))
    return (
        f"{notice} Dưới đây là trích đoạn để đối chiếu. "
        f"Đoạn này có thể chưa đủ để trả lời câu hỏi.\n\n“{quoted}” [{citation_id}]",
        label,
    )


class LLMClient:
    """Client kết nối trực tiếp mô hình Google Gemini."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.gemini_key = (gemini_api_key if gemini_api_key is not None else (GEMINI_API_KEY or "")).strip()
        self.model_name = (model_name or LLM_MODEL_NAME or "gemini-flash-lite-latest").strip()

    def generate_response(
        self,
        prompt: str,
        system_instruction: str = SYSTEM_PROMPT_ANTI_HALLUCINATION,
        context_chunks_for_fallback: Optional[List[Chunk]] = None,
        **kwargs,
    ) -> Tuple[str, str]:
        """Gọi model đã chọn hoặc hiển thị bằng chứng khi thiếu key hay gặp lỗi tạm thời."""
        if not self.gemini_key:
            return extractive_fallback(
                context_chunks_for_fallback,
                "Chưa cấu hình API Key (GEMINI_API_KEY).",
                "No API Key",
            )

        try:
            client = genai.Client(api_key=self.gemini_key, http_options={"timeout": 180000})
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip() if response else ""
            if text:
                return text, self.model_name
            return "Mô hình không trả về nội dung.", "Generation-Error (Empty)"
        except Exception as err:
            # Không chuyển chi tiết ngoại lệ hoặc thông tin xác thực ra giao diện.
            code = str(getattr(err, "code", ""))
            logging.getLogger(__name__).warning(
                "Gemini %s (%s)", type(err).__name__, code if code.isdigit() else "unknown"
            )
            if code in ("503", "504"):
                return extractive_fallback(
                    context_chunks_for_fallback,
                    f"Gemini tạm thời không phản hồi (HTTP {code}).",
                    f"HTTP {code}",
                )
            if code in ("401", "403"):
                return "Hãy kiểm tra API Key và quyền truy cập Gemini.", f"Generation-Error ({code})"
            return "Không thể tạo câu trả lời. Vui lòng kiểm tra cấu hình máy chủ.", "Generation-Error"

    generate_answer = generate_response
