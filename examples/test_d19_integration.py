"""D19b 验收测试：usage 记账是否接进主服务。

先填完 app/llm_client.py 的 TODO A 和 app/main.py 的 TODO B，再跑本脚本：
    .venv/Scripts/python.exe examples/test_d19_integration.py

不依赖真实 API key —— 用假的 chunk.usage 注入，验证两处接线是否正确。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import llm_client  # noqa: E402
from app.main import app, event_stream  # noqa: E402
from app.usage import build_usage_event  # noqa: E402

# 测试时禁用限流，避免多次调用被 429 干扰
from app.ratelimit import rate_limit_dependency  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS, FAIL = "✓", "✗"


async def test_todo_a_sink_capture():
    """TODO A：用假 stream 注入末块 usage，验证 stream_chat 会写进 usage_sink。"""
    print("=== TODO A：_real_stream 捕获 usage 写入 sink ===")

    class FakeUsage:
        prompt_tokens = 9
        completion_tokens = 54
        total_tokens = 63
        prompt_cache_hit_tokens = 0
        prompt_cache_miss_tokens = 9

    class FakeDelta:
        def __init__(self, content):
            self.content = content

    class FakeChoice:
        def __init__(self, content):
            self.delta = FakeDelta(content)
            self.finish_reason = "stop" if content is None else None

    class FakeChunk:
        def __init__(self, content=None, usage=None):
            self.choices = [FakeChoice(content)] if content is not None or usage else []
            self.usage = usage

    class FakeStream:
        def __aiter__(self):
            async def gen():
                yield FakeChunk("你")
                yield FakeChunk("好")
                yield FakeChunk(None, FakeUsage())  # 最后一块：无正文，带 usage
            return gen()

    class FakeClient:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    async def fake_open(*args, **kwargs):
        return FakeClient(), FakeStream()

    orig_open = llm_client._open_stream
    orig_has_key = llm_client.has_api_key
    llm_client._open_stream = fake_open
    llm_client.has_api_key = lambda: True
    try:
        sink = {}
        tokens = [t async for t in llm_client.stream_chat("你好", usage_sink=sink)]
        assert "".join(tokens) == "你好", f"正文不对：{tokens}"
        assert "usage" in sink, "usage_sink 里没有 'usage' —— TODO A 没生效？"
        u = sink["usage"]
        assert u["prompt_tokens"] == 9 and u["completion_tokens"] == 54, f"用量明细不对：{u}"
        print(f"  {PASS} 正文=你好，sink 捕获到 usage={u}")
    finally:
        llm_client._open_stream = orig_open
        llm_client.has_api_key = orig_has_key


async def test_todo_b_event():
    """TODO B：event_stream 在正文后、[DONE] 前发 [USAGE] 事件。"""
    print("\n=== TODO B：event_stream 发 [USAGE] 事件 ===")

    async def fake_stream_chat(
        message, temperature, persona="default", usage_sink=None, model="fast", history=None
    ):
        yield "你"
        yield "好"
        if usage_sink is not None:
            usage_sink["usage"] = {
                "prompt_tokens": 9,
                "completion_tokens": 54,
                "total_tokens": 63,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 9,
            }

    orig = llm_client.stream_chat
    # event_stream 所在模块引用的是 stream_chat 本体，需 patch 到 main 的命名空间
    import app.main as main_mod
    main_mod.stream_chat = fake_stream_chat
    try:
        events = [e async for e in event_stream("你好", 0.7, "alice")]
        lines = [e.strip() for e in events if e.strip()]
        assert lines[0].startswith("data: [META]"), "首条不是 [META]"
        assert lines[-1] == "data: [DONE]", "末条不是 [DONE]"
        usage_lines = [l for l in lines if l.startswith("data: [USAGE]")]
        assert usage_lines, "缺少 [USAGE] 事件 —— TODO B 没生效？"
        expected = "data: " + build_usage_event(
            {
                "prompt_tokens": 9, "completion_tokens": 54, "total_tokens": 63,
                "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 9,
            }
        )
        assert usage_lines[0] == expected, f"[USAGE] 内容不符：\n  实际={usage_lines[0]}\n  期望={expected}"
        print(f"  {PASS} 事件顺序正确，[USAGE]={usage_lines[0]}")
    finally:
        main_mod.stream_chat = orig


def test_backward_compat():
    """回归：旧接口不受影响，未登录 401、健康检查 200、公开 /chat 200。

    这里强制走模拟流，避免本机配了 DEEPSEEK_API_KEY 时真实链路返回 [USAGE]
    导致"模拟流不发 [USAGE]"的断言被误伤。
    """
    print("\n=== 向后兼容回归（强制模拟流）===")
    orig_has_key = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.post("/chat/stream", json={"message": "hi"}).status_code == 401
        tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
        r = client.post("/chat/stream", json={"message": "hi"}, headers={"Authorization": f"Bearer {tok}"})
        assert r.status_code == 200, f"带 token 应 200，实际 {r.status_code}"
        # 模拟流没有 usage，不应有 [USAGE] 事件，但必须有 [DONE]
        assert "[DONE]" in r.text, "缺少 [DONE]"
        assert "[USAGE]" not in r.text, "模拟流不该发 [USAGE]（没有 usage 数据）"
        print(f"  {PASS} /health 200、/chat/stream 无 token 401、带 token 200、模拟流不发 [USAGE]")
    finally:
        llm_client.has_api_key = orig_has_key


async def main():
    await test_todo_a_sink_capture()
    await test_todo_b_event()
    test_backward_compat()
    print("\n全部验收通过 ✓ —— TODO A 和 TODO B 都接通了")


if __name__ == "__main__":
    asyncio.run(main())
