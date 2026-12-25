"""D17 测试：Prompt 模板结构 + messages 组装 + 接口 persona 透传。

运行：
    .venv/Scripts/python.exe examples/test_d17.py

全部用 TestClient + force_mock，不依赖网络、不花 token。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.prompts import (  # noqa: E402
    PROMPTS,
    build_messages,
    get_template,
    list_personas,
)
from app.ratelimit import rate_limit_dependency  # noqa: E402

# 测试里跳过限流（D11 引入的依赖覆盖技巧）
app.dependency_overrides[rate_limit_dependency] = lambda: None
client = TestClient(app)

print("=== 1. 模板注册表完整性 ===")
names = list_personas()
assert "default" in names and "classifier" in names
for name in names:
    t = get_template(name)
    assert t.name == name, "模板 name 字段应与注册键一致"
    assert t.system.strip(), f"{name} 的 system 不能为空"
    print(f"  {name:<12} system {len(t.system)} 字, few-shot {len(t.examples)} 例 ✓")
print(f"  共 {len(names)} 个模板 ✓\n")

print("=== 2. 未知 persona 回退 default（不让非法参数导致 500）===")
assert get_template("不存在的模板").name == "default"
assert get_template("").name == "default"
print("  未知名字安全回退 ✓\n")

print("=== 3. default 模板组装：system + user 两条 ===")
msgs = build_messages("你好", persona="default")
assert len(msgs) == 2
assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
assert msgs[1]["content"] == "你好"
print("  结构正确，本轮输入在最后 ✓\n")

print("=== 4. classifier few-shot 组装：system + 3对样例 + user = 8 条 ===")
msgs = build_messages("这破软件真难用", persona="classifier")
assert len(msgs) == 8, f"期望 8 条，实际 {len(msgs)}"
assert msgs[0]["role"] == "system"
# 样例对：user/assistant 交替
assert msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant"
assert msgs[-1]["role"] == "user" and msgs[-1]["content"] == "这破软件真难用"
print("  few-shot 样例对交替排列 ✓\n")

print("=== 5. 多轮历史组装：system + 2条历史 + user ===")
history = [
    {"role": "user", "content": "我叫小明"},
    {"role": "assistant", "content": "你好小明"},
]
msgs = build_messages("我叫什么？", persona="default", history=history)
assert len(msgs) == 4
assert msgs[1] == history[0] and msgs[2] == history[1]
assert msgs[-1]["content"] == "我叫什么？"
print("  历史对话插在 system 和本轮输入之间 ✓\n")

print("=== 6. 接口层：登录 → 带 persona 调 /chat/stream ===")
login = client.post("/login", json={"username": "alice", "password": "alice123"})
assert login.status_code == 200
token = login.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

# 用 teacher 模板，检查 [META] 里带上了 persona
resp = client.post(
    "/chat/stream",
    json={"message": "装饰器是什么", "persona": "teacher"},
    headers=headers,
)
assert resp.status_code == 200
assert "[META] user=alice temperature=0.7 persona=teacher" in resp.text, resp.text[:200]
assert "[DONE]" in resp.text
print("  [META] 正确回显 persona=teacher ✓\n")

print("=== 7. 新字段校验：persona 超长应 422 ===")
resp = client.post(
    "/chat/stream",
    json={"message": "hi", "persona": "x" * 50},
    headers=headers,
)
assert resp.status_code == 422, f"期望 422，实际 {resp.status_code}"
print("  Pydantic 拦截超长 persona ✓\n")

app.dependency_overrides.clear()
print("=" * 50)
print("全部测试通过 ✓")
print("=" * 50)
