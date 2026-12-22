"""D9 SSE 流式接口测试。

用 TestClient 验证协议正确性（响应头、data 格式、[DONE] 结束）。
注意：TestClient 会把流式内容攒起来一次性返回，看不到逐字时序；
要看真实逐字效果，用 D9 教程里的 curl 方式连真实服务。

运行：.venv/Scripts/python.exe examples/test_d9.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402

# D11 起 /chat/stream 加了限流；本测试专注 SSE 协议，跳过限流避免误伤
app.dependency_overrides[rate_limit_dependency] = lambda: None

client = TestClient(app)

# D10 起 /chat/stream 需要鉴权：先登录拿 token
token = client.post(
    "/login", json={"username": "alice", "password": "alice123"}
).json()["access_token"]
auth_headers = {"Authorization": f"Bearer {token}"}

print("=== 1. POST /chat/stream 流式接口 ===\n")
resp = client.post(
    "/chat/stream",
    json={"message": "你好", "temperature": 0.8},
    headers=auth_headers,
)

print(f"状态码: {resp.status_code}")
print("响应头:")
for key in ["content-type", "cache-control", "x-accel-buffering"]:
    print(f"  {key}: {resp.headers.get(key)}")

body = resp.text
lines = [line for line in body.splitlines() if line.strip()]
print(f"\n共 {len(lines)} 条 data 消息")
print("前 3 条:")
for line in lines[:3]:
    print(f"  {line}")
print("最后 2 条:")
for line in lines[-2:]:
    print(f"  {line}")

# 协议断言
assert resp.status_code == 200, "状态码应为 200"
assert "text/event-stream" in resp.headers["content-type"], "Content-Type 错误"
assert resp.headers["cache-control"] == "no-cache", "Cache-Control 错误"
assert resp.headers["x-accel-buffering"] == "no", "X-Accel-Buffering 错误"
assert all(line.startswith("data: ") for line in lines), "有消息不符合 data: 格式"
assert lines[-1] == "data: [DONE]", "缺少 [DONE] 结束信号"
assert "[META] user=alice temperature=0.8" in body, "缺少元数据事件"
print("\n全部断言通过 ✓")

print("\n=== 2. 校验仍然生效（流式接口也走 Pydantic）===\n")
resp2 = client.post(
    "/chat/stream",
    json={"message": "", "temperature": 0.5},
    headers=auth_headers,
)
print(f"空消息状态码: {resp2.status_code}")
print(f"响应: {resp2.json()}")
assert resp2.status_code == 422, "空消息应被校验拦截"

print("\n=== 3. D8 的 /chat 仍正常（回归测试）===\n")
resp3 = client.post("/chat", json={"message": "你好"})
print(f"状态码: {resp3.status_code}, 响应: {resp3.json()}")
assert resp3.status_code == 200

print("\n所有测试通过 ✓")
