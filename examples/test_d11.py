"""D11 限流与重试测试。

限流：连续请求超过阈值 → 429 + Retry-After 头
重试：独立脚本 d11_retry_demo.py 演示，这里测装饰器的次数控制

运行：.venv/Scripts/python.exe examples/test_d11.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.ratelimit import limiter, retry_with_backoff  # noqa: E402

client = TestClient(app)


def login_token() -> str:
    return client.post(
        "/login", json={"username": "alice", "password": "alice123"}
    ).json()["access_token"]


print("=== 1. 限流：连续请求直到被 429 ===\n")
limiter.reset()  # 开始前清空计数
token = login_token()
headers = {"Authorization": f"Bearer {token}"}

statuses = []
for i in range(1, 8):
    # 注意：流式接口会真的逐字生成，TestClient 会等它生成完（约 1 秒）
    # 为了快速测限流，改用 /chat 不行（它没限流）；这里直接测依赖逻辑
    resp = client.post(
        "/chat/stream",
        json={"message": "hi"},
        headers=headers,
    )
    statuses.append(resp.status_code)
    print(f"  第 {i} 次: {resp.status_code}", end="")
    if resp.status_code == 429:
        print(f"  code={resp.json()['code']}  message={resp.json()['message']}  Retry-After={resp.headers.get('retry-after')}")
    else:
        print()

# 前 5 次应放行(200)，第 6、7 次应被限流(429)
assert statuses[:5] == [200] * 5, f"前5次应放行，实际 {statuses[:5]}"
assert statuses[5:] == [429] * 2, f"第6、7次应限流，实际 {statuses[5:]}"
print("限流阈值生效：5 次放行，之后 429 ✓")

print("\n=== 2. 限流器单独测：窗口过期后恢复 ===\n")
limiter.reset()
from app.ratelimit import RateLimiter  # noqa: E402

small = RateLimiter(max_requests=2, window_seconds=1)
assert small.check("ip1") == 0.0   # 放行
assert small.check("ip1") == 0.0   # 放行
wait = small.check("ip1")
assert wait > 0, "第3次应被限流"
print(f"第3次需等待 {wait:.2f} 秒")
import time  # noqa: E402

time.sleep(1.1)  # 等窗口过去
assert small.check("ip1") == 0.0, "窗口过期后应恢复放行"
print("窗口过期后恢复放行 ✓")

print("\n=== 3. 重试装饰器：失败 N 次后成功 ===\n")
calls = {"n": 0}


async def flaky():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ValueError("模拟失败")
    return "ok"


@retry_with_backoff(max_attempts=5, base_delay=0.01, jitter=False)
async def wrapped():
    return await flaky()


result = asyncio.run(wrapped())
assert result == "ok"
assert calls["n"] == 3, f"应调用3次才成功，实际 {calls['n']}"
print(f"第 {calls['n']} 次成功，重试生效 ✓")

print("\n=== 4. 重试装饰器：耗尽次数后放弃 ===\n")
calls2 = {"n": 0}


async def never_ok():
    calls2["n"] += 1
    raise RuntimeError("一直失败")


@retry_with_backoff(max_attempts=3, base_delay=0.01, jitter=False)
async def wrapped2():
    return await never_ok()


try:
    asyncio.run(wrapped2())
    assert False, "应抛异常"
except RuntimeError:
    pass
assert calls2["n"] == 3, f"应尝试3次，实际 {calls2['n']}"
print(f"尝试 {calls2['n']} 次后放弃 ✓")

print("\n全部测试通过 ✓")
