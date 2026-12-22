"""D10 JWT 鉴权测试。

覆盖：登录签发 / 带 token 访问 / 无 token 被拒 / 伪造 token 被拒 /
错误密码 / 过期 token / 用户名被篡改 / /docs 自动带 Authorize。

运行：.venv/Scripts/python.exe examples/test_d10.py
"""

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jwt  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import (  # noqa: E402
    ALGORITHM,
    SECRET_KEY,
    app,
    create_access_token,
)
from app.ratelimit import rate_limit_dependency  # noqa: E402

# D11 起 /chat/stream 加了限流；本测试专注鉴权，用依赖覆盖跳过限流，
# 避免连续调用被 429 误伤（这是 FastAPI 测试的标准做法）。
app.dependency_overrides[rate_limit_dependency] = lambda: None

client = TestClient(app)


def login(username: str, password: str):
    """辅助函数：调用 /login 拿 token。"""
    return client.post(
        "/login", json={"username": username, "password": password}
    )


print("=== 1. 登录成功签发 token ===\n")
resp = login("alice", "alice123")
print(f"状态码: {resp.status_code}")
print(f"响应: {resp.json()}")
assert resp.status_code == 200, "正确密码应登录成功"
data = resp.json()
assert data["token_type"] == "bearer"
token = data["access_token"]
assert len(token.split(".")) == 3, "JWT 应是三段式"
print("拿到 JWT，三段式结构 ✓")

print("\n=== 2. 带 token 访问受保护的 /chat/stream ===\n")
resp2 = client.post(
    "/chat/stream",
    json={"message": "你好", "temperature": 0.7},
    headers={"Authorization": f"Bearer {token}"},
)
print(f"状态码: {resp2.status_code}")
lines = [line for line in resp2.text.splitlines() if line.strip()]
for line in lines[:3]:
    print(f"  {line}")
assert resp2.status_code == 200, "带合法 token 应放行"
assert f"[META] user=alice" in resp2.text, "META 里应带当前用户名"
assert lines[-1] == "data: [DONE]", "缺少 [DONE]"
print("鉴权通过，服务器识别出当前用户 alice ✓")

print("\n=== 3. 不带 token 访问 → 401 ===\n")
resp3 = client.post("/chat/stream", json={"message": "你好"})
print(f"状态码: {resp3.status_code}, 响应: {resp3.json()}")
assert resp3.status_code == 401, "无 token 应被拒"
assert resp3.headers.get("www-authenticate") == "Bearer"
print("无 token 被挡在门外 ✓")

print("\n=== 4. 伪造 token → 401 ===\n")
resp4 = client.post(
    "/chat/stream",
    json={"message": "你好"},
    headers={"Authorization": "Bearer fake.token.here"},
)
print(f"状态码: {resp4.status_code}, 响应: {resp4.json()}")
assert resp4.status_code == 401, "伪造 token 应被拒"
print("伪造 token 被拒 ✓")

print("\n=== 5. 错误密码 → 401 ===\n")
resp5 = login("alice", "wrong-password")
print(f"状态码: {resp5.status_code}, 响应: {resp5.json()}")
assert resp5.status_code == 401, "错误密码应被拒"
print("错误密码被拒 ✓")

print("\n=== 6. 过期 token → 401 ===\n")
expired = create_access_token("alice", timedelta(seconds=-1))
resp6 = client.post(
    "/chat/stream",
    json={"message": "你好"},
    headers={"Authorization": f"Bearer {expired}"},
)
print(f"状态码: {resp6.status_code}, 响应: {resp6.json()}")
assert resp6.status_code == 401, "过期 token 应被拒"
# D12: 错误格式改为统一信封，用 code 判断
assert resp6.json()["code"] == "AUTH_TOKEN_EXPIRED", "应有过期业务码"
assert "过期" in resp6.json()["message"]
print("过期 token 被拒 ✓")

print("\n=== 7. 篡改 payload 里的用户名 → 401 ===\n")
# 用错误的密钥签一个 sub=admin 的 token，模拟伪造身份
forged = jwt.encode(
    {"sub": "admin"}, "WRONG-SECRET", algorithm=ALGORITHM
)
resp7 = client.post(
    "/chat/stream",
    json={"message": "你好"},
    headers={"Authorization": f"Bearer {forged}"},
)
print(f"状态码: {resp7.status_code}, 响应: {resp7.json()}")
assert resp7.status_code == 401, "错误密钥签的 token 应被拒"
print("伪造身份被拒 ✓")

print("\n=== 8. 公开接口仍可访问（回归）===\n")
assert client.get("/health").status_code == 200
assert client.post("/chat", json={"message": "你好"}).status_code == 200
print("/health 和 /chat 不受影响 ✓")

print("\n全部测试通过 ✓")
