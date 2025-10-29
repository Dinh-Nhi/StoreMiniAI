import numpy as np
from sentence_transformers import SentenceTransformer, util
from db import connect_db

# -------------------------------
# Tải mô hình hiểu ngôn ngữ
# -------------------------------
print("🧠 Đang tải mô hình AI...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------------------------------
# Tải sản phẩm từ DB
# -------------------------------
def load_products():
    conn = connect_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, name, description, base_price, discount
        FROM public.products
        WHERE is_show = true OR is_show IS NULL
        LIMIT 500;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

# -------------------------------
# Lấy lịch sử của user
# -------------------------------
def get_user_history(user_id):
    conn = connect_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT p.id, p.name, p.description, p.base_price, p.discount
        FROM public.user_activity_log ual
        JOIN public.products p ON p.id = ual.product_id
        WHERE ual.user_id = %s;
    """, (user_id,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

# -------------------------------
# Gợi ý sản phẩm
# -------------------------------
def recommend_products(user_id: int, message: str, top_k=5):
    # Nếu user có lịch sử
    history = get_user_history(user_id)
    if history:
        product_texts = [f"{p[1]} {p[2] or ''}" for p in history]
        products = history
    else:
        products = load_products()
        product_texts = [f"{p[1]} {p[2] or ''}" for p in products]

    product_embeddings = model.encode(product_texts, convert_to_tensor=True)
    query_emb = model.encode(message, convert_to_tensor=True)
    cos_scores = util.cos_sim(query_emb, product_embeddings)[0]
    top_results = np.argsort(-cos_scores)[:top_k]

    recommendations = []
    for idx in top_results:
        p = products[int(idx)]
        discount_value = float(p[4] or 0)
        discount_display = int(discount_value) if discount_value.is_integer() else discount_value
        discount_text = f" (Giảm {discount_display}%)" if discount_value > 0 else ""
        recommendations.append({
            "id": p[0],
            "name": p[1],
            "price": f"{float(p[3] or 0):,.0f}₫",
            "discount": discount_text
        })
    return recommendations
