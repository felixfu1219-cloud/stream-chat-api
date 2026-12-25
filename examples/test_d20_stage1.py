"""D20-4 阶段 1 综合验收：D15~D20 全链路回归。

运行：
    .venv/Scripts/python.exe examples/test_d20_stage1.py

设计原则：
    - 核心契约用假 SDK / 模拟流验证，不依赖网络、不花 token、可重复跑
    - 最后一项在检测到 DEEPSEEK_API_KEY 时，真跑一轮"客服查订单 + 追问"综合场景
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
from app.models import MODEL_ALIASES, get_model  # noqa: E402
from app.prompts import list_personas  # noqa: E402
from app.ratelimit import limiter, rate_limit_dependency  # noqa: E402
from app.session import SESSIONS, get_history  # noqa: E402
from app.tools import execute_tool  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS = "✓"
TOKEN = None


def login_token() -> str:
    global TOKEN
    if TOKEN is None:
        client = TestClient(app)
        r = client.post("/login", json={"username": "alice", "password": "alice123"})
        assert r.status_code == 200
        TOKEN = r.json()["access_token"]
    return TOKEN


def auth_headers(**extra) -> dict:
    return {"Authorization": f"Bearer {login_token()}", **extra}


def test_contract_and_ratelimit():
    """基础契约：健康检查、鉴权、统一错误信封、限流 429。"""
    print("=== 1. 基础契约与限流 ===")
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "version": "0.1.0"}
    r = client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer"
    assert "request_id" in r.json(), "错误信封缺 request_id"
    assert client.post("/login", json={"username": "alice", "password": "wrong"}).status_code == 401

    # 单独放开限流验证 429（用独立 XFF IP + 模拟流，测完恢复）
    orig_has_key = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    app.dependency_overrides.pop(rate_limit_dependency, None)
    limiter.reset()
    try:
        headers = auth_headers(**{"X-Forwarded-For": "203.0.113.99"})
        codes = [client.post("/chat/stream", json={"message": "hi"}, headers=headers).status_code
                 for _ in range(6)]
        assert codes[:5] == [200] * 5 and codes[5] == 429, f"限流未按预期生效：{codes}"
        assert "Retry-After" in client.post(
            "/chat/stream", json={"message": "hi"}, headers=headers
        ).headers
    finally:
        limiter.reset()
        llm_client.has_api_key = orig_has_key
        app.dependency_overrides[rate_limit_dependency] = lambda: None
    print(f"  {PASS} /health 200、无 token 401（含 WWW-Authenticate/request_id）、第 6 次 429")


def test_sse_protocol_and_fallback():
    """SSE 协议顺序、[META] 字段、未知参数回退、模拟流无 [USAGE]。"""
    print("\n=== 2. SSE 协议与参数回退（模拟流）===")
    orig_has_key = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        client = TestClient(app)
        r = client.post(
            "/chat/stream",
            json={
                "message": "你好",
                "persona": "not-exist",
                "model": "not-exist",
                "use_tools": False,
            },
            headers=auth_headers(),
        )
        assert r.status_code == 200, f"未知参数导致 {r.status_code}"
        lines = [x.strip() for x in r.text.splitlines() if x.strip()]
        assert lines[0].startswith("data: [META]"), "首条不是 [META]"
        for field in ("user=alice", "persona=not-exist", "model=not-exist", "session_id=", "use_tools=0"):
            assert field in lines[0], f"[META] 缺 {field}：{lines[0]}"
        assert lines[-1] == "data: [DONE]", "末条不是 [DONE]"
        assert "[USAGE]" not in r.text, "模拟流不该有 [USAGE]"
        body = "".join(
            x[len("data: "):] for x in lines[1:-1]
            if x.startswith("data: ") and not x.startswith("data: [")
        )
        assert "模拟的流式回复" in body, "正文缺失"
        sid = lines[0].split("session_id=")[1].split()[0]
        assert len(get_history(sid)) == 2, "单轮问答写回历史失败"
    finally:
        llm_client.has_api_key = orig_has_key
    print(f"  {PASS} [META]→正文→[DONE]，未知 persona/model 不 500，模拟流无 [USAGE]")


def test_registries():
    """Prompt / 模型 / 工具三张注册表。"""
    print("\n=== 3. 注册表完整性 ===")
    personas = list_personas()
    assert set(personas) >= {"default", "concise", "teacher", "classifier", "support"}
    assert MODEL_ALIASES == {"fast": "deepseek-flash", "pro": "deepseek-v4-pro"}
    assert get_model("unknown") == "deepseek-flash"
    hit = json.loads(execute_tool("get_order_status", '{"order_id":"a1002"}'))
    assert hit["status"] == "待付款"
    assert "error" in json.loads(execute_tool("get_order_status", '{"order_id":"NONE"}'))
    print(f"  {PASS} persona={personas}，model={list(MODEL_ALIASES)}，工具分发正确")


async def test_tool_call_and_error():
    """假 SDK 两阶段工具调用 + 流内 [ERROR] 不污染历史。"""
    print("\n=== 4. 工具调用链路与错误兜底 ===")
    import openai

    calls: list[dict] = []
    tc = SimpleNamespace(
        id="call_9",
        function=SimpleNamespace(name="get_order_status", arguments='{"order_id":"A1001"}'),
    )
    assistant_msg = SimpleNamespace(
        content=None, tool_calls=[tc],
        model_dump=lambda: {"role": "assistant", "tool_calls": [{
            "id": "call_9", "type": "function",
            "function": {"name": "get_order_status", "arguments": '{"order_id":"A1001"}'},
        }]},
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
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="已发货"))],
                    usage=None,
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=50, completion_tokens=20, total_tokens=70,
                        prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=50,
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

    orig_openai = openai.AsyncOpenAI
    openai.AsyncOpenAI = lambda **kwargs: FakeClient()
    try:
        sink: dict = {}
        out = "".join([
            t async for t in llm_client.stream_chat_with_tools(
                "查 A1001", persona="support", usage_sink=sink, model="pro"
            )
        ])
        assert out == "已发货"
        assert len(calls) == 2 and calls[1]["model"] == "deepseek-v4-pro"
        assert "tools" not in calls[1]
        assert all(c["extra_body"]["thinking"] == {"type": "disabled"} for c in calls)
        tool_msgs = [m for m in calls[1]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "call_9"
        assert sink["usage"]["total_tokens"] == 110
    finally:
        openai.AsyncOpenAI = orig_openai
    print(f"  {PASS} 两阶段 tool_calls 回填正常，model=pro 生效，usage 合并 total=110")

    # [ERROR] 场景：流内失败仍以 [DONE] 收尾，且不写回半截历史
    SESSIONS.clear()
    orig_stream_chat = main_mod.stream_chat

    async def failing_stream(*args, **kwargs):
        yield "半截内容"
        raise llm_client.LLMError("模拟上游失败", retryable=False)

    main_mod.stream_chat = failing_stream
    try:
        events = [e.strip() async for e in event_stream("你好", 0.7, "alice")]
        assert any("[ERROR] code=LLM_ERROR" in e for e in events), "缺少 [ERROR] 事件"
        assert events[-1] == "data: [DONE]", "错误后仍须 [DONE] 收尾"
        sid = events[0].split("session_id=")[1].split()[0]
        assert get_history(sid) == [], "出错不应写回半截回复"
    finally:
        main_mod.stream_chat = orig_stream_chat
    print(f"  {PASS} 流内错误发 [ERROR] + [DONE]，会话历史保持干净")


def test_real_support_conversation():
    """真实 DeepSeek 综合场景：客服查订单 + 同会话追问。"""
    if not llm_client.has_api_key():
        print("\n=== 5. 真实 DeepSeek 综合场景：跳过（未设 key）===")
        return
    print("\n=== 5. 真实 DeepSeek 综合场景（客服查订单 + 追问）===")
    client = TestClient(app)

    def ask(msg, sid=None):
        body = {"message": msg, "persona": "support", "use_tools": True}
        if sid:
            body["session_id"] = sid
        r = client.post("/chat/stream", json=body, headers=auth_headers())
        assert r.status_code == 200, f"HTTP {r.status_code}"
        lines = [x.strip() for x in r.text.splitlines() if x.strip()]
        assert "[ERROR]" not in r.text, f"流内报错：{r.text}"
        assert lines[-1] == "data: [DONE]"
        assert lines[-2].startswith("data: [USAGE]"), "缺少 [USAGE]"
        sid_out = lines[0].split("session_id=")[1].split()[0]
        content = "".join(
            x[len("data: "):] for x in lines[1:-2]
            if x.startswith("data: ") and not x.startswith("data: [")
        )
        return sid_out, content, lines[-2]

    sid1, c1, u1 = ask("查一下订单 A1001 到哪了？")
    sid2, c2, u2 = ask("它预计什么时候送达？", sid1)
    assert sid1 == sid2, "两轮 session_id 不一致"
    assert "2026-12-27" in c1 or "已发货" in c1, f"第 1 轮未查到订单：{c1}"
    assert c2, "第 2 轮无回复"
    print(f"  {PASS} session_id={sid1}")
    print(f"      第 1 轮：{c1}\n      {u1}")
    print(f"      第 2 轮：{c2}\n      {u2}")


async def main():
    test_contract_and_ratelimit()
    test_sse_protocol_and_fallback()
    test_registries()
    await test_tool_call_and_error()
    test_real_support_conversation()
    print("\n阶段 1 综合验收全部通过 ✓")


if __name__ == "__main__":
    asyncio.run(main())
