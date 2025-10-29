from fastapi import FastAPI
from pydantic import BaseModel
from recommender import recommend_products
import os
from dotenv import load_dotenv

# Load .env
load_dotenv()

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="ShopMini AI Recommender")

# ✅ Thêm cấu hình CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # hoặc ["http://localhost:5173"] cho bảo mật hơn
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class ChatRequest(BaseModel):
    user_id: int
    message: str

@app.post("/chat")
def chat_with_ai(req: ChatRequest):
    recommendations = recommend_products(req.user_id, req.message)

    if not recommendations:
        return {
            "reply": (
                f"🤔 ShopMini xin lỗi nhé! Hiện tại mình chưa tìm thấy sản phẩm phù hợp với yêu cầu "
                f"'{req.message}'. Bạn có thể mô tả rõ hơn để Shop gợi ý chính xác hơn không ạ?"
            )
        }

    base_url = os.getenv("PRODUCT_DETAIL_URL", "https://shopmini.vn/product")

    reply_lines = [
        f"💚 ShopMini đây! Mình vừa tìm được vài món hợp với yêu cầu '{req.message}' của bạn nè:"
    ]

    for i, p in enumerate(recommendations, 1):
        product_link = f"{base_url}/{p['id']}"
        reply_lines.append(
            f"  {i}. [{p['name']}]({product_link}) — {p['price']}{p['discount']}"
        )

    reply_lines.append("✨ Bạn cần Shop tư vấn thêm gì không?")

    reply = "\n".join(reply_lines)

    # ✅ Chỉ trả về reply
    return {"reply": reply}
