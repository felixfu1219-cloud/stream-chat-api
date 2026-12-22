"""D8 接口测试：用 FastAPI TestClient 验证路由与 Pydantic 校验。

TestClient 的好处：不用手动开服务、不用 curl，直接在 Python 里发 HTTP 请求。
运行：.venv/Scripts/python.exe examples/test_d8.py
"""

import sys
from pathlib import Path

# 从 examples/ 运行时，项目根目录不在 sys.path 里，手动加进去。
# 这样无论在哪运行脚本，都能 import app。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def show(title: str, resp) -> None:
    """统一打印测试结果。"""
    print(f"\n=== {title} ===")
    print(f"状态码: {resp.status_code}")
    print(f"响应:   {resp.json()}")


# 1. /health 仍然正常（D7 的回归测试）
show("1. GET /health（D7 回归）", client.get("/health"))

# 2. /chat 正常请求：只传必填的 message
show(
    "2. POST /chat 正常（只传 message）",
    client.post("/chat", json={"message": "你好"}),
)

# 3. /chat 传全部字段 + request id（验证依赖注入）
show(
    "3. POST /chat 带 temperature 和 request id",
    client.post(
        "/chat",
        json={"message": "我给你讲个笑话吧", "temperature": 1.2},
        params={"x_request_id": "req-12345"},
    ),
)

# 4. 校验失败：message 为空（min_length=1）
show(
    "4. POST /chat 空消息（应 422）",
    client.post("/chat", json={"message": ""}),
)

# 5. 校验失败：temperature 超范围（le=2.0）
show(
    "5. POST /chat 温度超限（应 422）",
    client.post("/chat", json={"message": "hi", "temperature": 3.5}),
)

# 6. 校验失败：缺少必填字段 message
show(
    "6. POST /chat 缺字段（应 422）",
    client.post("/chat", json={"temperature": 0.5}),
)

# 7. 路径参数：item_id 是整数
show("7. GET /items/42（路径参数）", client.get("/items/42"))

# 8. 路径参数类型错误：传非数字（应 422）
show("8. GET /items/abc（类型错误应 422）", client.get("/items/abc"))

# 9. Query 参数正常
show(
    "9. GET /items/7?q=hello（Query 参数）",
    client.get("/items/7", params={"q": "hello"}),
)

# 10. Query 参数超长（max_length=20，应 422）
show(
    "10. GET /items/7?q=超长（应 422）",
    client.get("/items/7", params={"q": "a" * 25}),
)

print("\n=== 测试全部执行完毕 ===")
