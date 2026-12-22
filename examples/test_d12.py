"""D12 统一错误码与日志测试。

验证：
1. 所有错误都是统一信封结构（code/message/request_id/details）
2. 不同错误有不同业务码
3. request_id：请求带什么就回传什么，没带就自动生成
4. Pydantic 422 也转成信封
5. X-Request-Id 响应头存在

运行：.venv/Scripts/python.exe examples/test_d12.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402

# 本测试专注错误格式，跳过限流避免连续调用被 429 干扰
app.dependency_overrides[rate_limit_dependency] = lambda: None

client = TestClient(app)

ENVELOPE_KEYS = {"code", "message", "request_id", "details"}


def assert_envelope(resp):
    """断言响应体是统一信封结构。"""
    body = resp.json()
    assert ENVELOPE_KEYS.issubset(body.keys()), f"缺字段: {body}"
    return body


print("=== 1. 错误密码 → 统一信封 + 业务码 ===\n")
resp = client.post(
    "/login", json={"username": "alice", "password": "wrong"}
)
body = assert_envelope(resp)
print(f"状态码 {resp.status_code}, 响应: {body}")
assert resp.status_code == 401
assert body["code"] == "AUTH_BAD_CREDENTIALS"
print("✓\n")

print("=== 2. Pydantic 422 校验 → 统一信封 ===\n")
token = client.post(
    "/login", json={"username": "alice", "password": "alice123"}
).json()["access_token"]
resp2 = client.post(
    "/chat/stream",
    json={"message": "", "temperature": 0.7},
    headers={"Authorization": f"Bearer {token}"},
)
body2 = assert_envelope(resp2)
print(f"状态码 {resp2.status_code}, 响应: {body2}")
assert resp2.status_code == 422
assert body2["code"] == "VALIDATION_ERROR"
assert "message" in body2["details"], "details 应含字段级提示"
print("✓\n")

print("=== 3. 无 token → 统一信封（含 WWW-Authenticate 头）===\n")
resp3 = client.post("/chat/stream", json={"message": "hi"})
body3 = assert_envelope(resp3)
print(f"状态码 {resp3.status_code}, 响应: {body3}")
assert resp3.status_code == 401
assert resp3.headers.get("www-authenticate") == "Bearer"
print("✓\n")

print("=== 4. request_id 透传：带什么回什么 ===\n")
resp4 = client.post(
    "/login",
    json={"username": "alice", "password": "wrong"},
    headers={"X-Request-Id": "req-test-123"},
)
body4 = assert_envelope(resp4)
print(f"信封 request_id = {body4['request_id']}")
print(f"响应头 X-Request-Id = {resp4.headers.get('x-request-id')}")
assert body4["request_id"] == "req-test-123", "信封里的 id 应等于请求带的"
assert resp4.headers.get("x-request-id") == "req-test-123", "响应头应回传 id"
print("✓\n")

print("=== 5. request_id 自动生成：没带也有 ===\n")
resp5 = client.get("/health")
print(f"响应头 X-Request-Id = {resp5.headers.get('x-request-id')}")
assert resp5.headers.get("x-request-id"), "没带时也应自动生成"
print("✓\n")

print("=== 6. 404 未找到 → 统一信封 ===\n")
resp6 = client.get("/no-such-path")
body6 = assert_envelope(resp6)
print(f"状态码 {resp6.status_code}, 响应: {body6}")
assert resp6.status_code == 404
assert body6["code"] == "NOT_FOUND"
print("✓\n")

print("全部测试通过 ✓")
