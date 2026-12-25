"""D20-3 验收：客服人设 + 工具调用是否接进主服务。

先补齐 3 处 TODO：
    ① app/tools.py      execute_tool()
    ② app/prompts.py    support 模板的 system
    ③ app/llm_client.py stream_chat_with_tools() 的 tool_calls 回填

然后跑：
    .venv/Scripts/python.exe examples/d20_tools_practice.py

前 4 项不依赖真实 API key；最后一项有 key 时真跑客服查订单。
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import app.llm_client as llm_client  # noqa: E402
import app.main as main_mod  # noqa: E402
from app.main import app, event_stream  # noqa: E402
from app.prompts import get_template, list_personas  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402
from app.tools import execute_tool  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS = "✓"


def test_support_prompt():
    """TODO ②：support 模板已注册且四要素 Prompt 非空。"""
    print("=== 1. 客服 Prompt 模板 ===")
    assert "support" in list_personas(), "support 模板未注册"
    system = get_template("support").system
    assert len(system.strip()) >= 60, "support 的 system 太短/为空 —— TODO ② 没填？"
    assert "订单" in system and "客服" in system, "system 应体现客服角色与订单任务"
    print(f"  {PASS} support 模板已就绪（{len(system)} 字，{len(get_template('support').examples)} 条 few-shot）")


def test_execute_tool():
    """TODO ①：工具分发器（命中 / 查无 / 未知工具）。"""
    print("\n=== 2. 工具分发器 ===")
    hit = json.loads(execute_tool("get_order_status", '{"order_id": "a1001"}'))
    assert hit["order_id"] == "A1001" and hit["status"] == "已发货", f"查询结果不对：{hit}"
    miss = json.loads(execute_tool("get_order_status", '{"order_id": "NOPE"}'))
    assert "error" in miss, f"查无订单应返回 error：{miss}"
    unknown = json.loads(execute_tool("no_such_tool", "{}"))
    assert "error" in unknown, f"未知工具应返回 error：{unknown}"
    print(f"  {PASS} A1001→{hit['status']}，查无/未知工具均友好返回")


async def test_two_phase_sdk():
    """TODO ③：假 SDK 验证两阶段调用、tool 回填、thinking 关闭、usage 合并。"""
    print("\n=== 3. 两阶段工具调用（假 SDK，不花 token）===")
    import openai

    calls: list[dict] = []
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="get_order_status", arguments='{"order_id": "A1001"}'
        ),
    )
    assistant_msg = SimpleNamespace(
        content=None,
        tool_calls=[tc],
        model_dump=lambda: {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_order_status", "arguments": '{"order_id": "A1001"}'},
            }],
        },
    )
    resp1 = SimpleNamespace(
        choices=[SimpleNamespace(message=assistant_msg)],
        usage=SimpleNamespace(
            prompt_tokens=30, completion_tokens=10, total_tokens=40,
            prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=30,
        ),
    )

    class FakeStream:
        def __aiter__(self):
            async def gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="订单 A1001 已发货"))],
                    usage=None,
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=50, completion_tokens=20, total_tokens=70,
                        prompt_cache_hit_tokens=5, prompt_cache_miss_tokens=45,
                    ),
                )
            return gen()

    class FakeCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            return FakeStream() if kwargs.get("stream") else resp1

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    orig_async_openai = openai.AsyncOpenAI
    openai.AsyncOpenAI = lambda **kwargs: FakeClient()
    try:
        sink: dict = {}
        tokens = [
            t async for t in llm_client.stream_chat_with_tools(
                "查一下 A1001", persona="support", usage_sink=sink, model="fast"
            )
        ]
        assert "".join(tokens) == "订单 A1001 已发货", f"正文不对：{tokens}"
        assert len(calls) == 2, f"应是两阶段调用，实际 {len(calls)} 轮"
        assert calls[0]["tools"], "第 1 轮应带 tools 定义"
        assert "tools" not in calls[1], "第 2 轮不应再传 tools（避免循环）"
        assert all(
            c.get("extra_body", {}).get("thinking") == {"type": "disabled"} for c in calls
        ), "两轮都必须关闭 thinking"
        assert calls[1]["model"] == "deepseek-flash", "model 别名未生效"
        msgs = calls[1]["messages"]
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "call_1", (
            f"tool 消息回填不对 —— TODO ③ 没填？messages={msgs}"
        )
        assert "已发货" in tool_msgs[0]["content"]
        assert sink["usage"] == {
            "prompt_tokens": 80, "completion_tokens": 30, "total_tokens": 110,
            "prompt_cache_hit_tokens": 5, "prompt_cache_miss_tokens": 75,
        }, f"两轮 usage 合并不对：{sink.get('usage')}"
        print(f"  {PASS} 两轮 thinking=disabled，tool_call_id=call_1，合并 usage={sink['usage']}")
    finally:
        openai.AsyncOpenAI = orig_async_openai


async def test_sse_use_tools():
    """端到端：use_tools=1 时 [META] 回显，且 [USAGE] 在 [DONE] 之前。"""
    print("\n=== 4. SSE 接线（模拟工具链路）===")
    orig = main_mod.stream_chat_with_tools
    orig_has_key = llm_client.has_api_key

    async def fake_with_tools(message, temperature=0.7, persona="support",
                              history=None, usage_sink=None, model="fast"):
        yield "订单 A1001 已发货"
        if usage_sink is not None:
            usage_sink["usage"] = {
                "prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40,
                "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 30,
            }

    main_mod.stream_chat_with_tools = fake_with_tools
    llm_client.has_api_key = lambda: False
    try:
        events = [
            e.strip() async for e in event_stream(
                "查一下 A1001", 0.7, "alice", persona="support", use_tools=True
            ) if e.strip()
        ]
        assert events[0].startswith("data: [META]") and "use_tools=1" in events[0]
        assert events[-2].startswith("data: [USAGE]"), f"缺少 [USAGE]：{events}"
        assert events[-1] == "data: [DONE]"
        print(f"  {PASS} {events[0]}\n      {events[-2]}")
    finally:
        main_mod.stream_chat_with_tools = orig
        llm_client.has_api_key = orig_has_key


def test_real_support():
    """有 key 时真跑一次客服查订单。"""
    if not llm_client.has_api_key():
        print("\n=== 5. 真实 DeepSeek 客服：跳过（未设 key）===")
        return
    print("\n=== 5. 真实 DeepSeek 客服查订单 ===")
    client = TestClient(app)
    tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
    r = client.post(
        "/chat/stream",
        json={"message": "查一下订单 A1001 到哪了？", "persona": "support", "use_tools": True},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r.status_code == 200, f"HTTP {r.status_code}"
    lines = [x.strip() for x in r.text.splitlines() if x.strip()]
    content = "".join(
        x[len("data: "):] for x in lines[1:]
        if x.startswith("data: ") and not x.startswith("data: [")
    )
    usage = [x for x in lines if x.startswith("data: [USAGE]")]
    assert "[ERROR]" not in r.text, f"流内报错：{r.text}"
    assert usage and lines[-1] == "data: [DONE]"
    print(f"  {PASS} 回复：{content}")
    print(f"      {usage[0]}")


async def main():
    test_support_prompt()
    test_execute_tool()
    await test_two_phase_sdk()
    await test_sse_use_tools()
    test_real_support()
    print("\nD20-3 全部验收通过 ✓")


if __name__ == "__main__":
    asyncio.run(main())
